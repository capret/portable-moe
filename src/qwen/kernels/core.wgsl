@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(2) var<storage, read_write> state: array<f32>;

// One aligned word of signed codes per lane and four words of
// packed scales at the end of every 256-value projection stripe.
fn stripe_q8(word:u32,lane:u32)->vec4f {
    let scale=unpack2x16float(weights[word+64u+lane/16u])[lane/8u%2u];
    return vec4f(unpack4xI8(weights[word+lane]))*scale;
}

fn load_weights(i:u32)->vec4f{
    var a:vec4f;
    if(op.w==8u){
        a=stripe_q8(i/256u*68u,i%256u/4u);
    } else if(op.w==30u){
        a=vec4f(bf(i),bf(i+1u),bf(i+2u),bf(i+3u));
    }else{
        a=vec4f(fp(i),fp(i+1u),fp(i+2u),fp(i+3u));
    }

    return a;
}

// Each lane owns four adjacent weights. Two Q8_0 blocks occupy 17 words.
fn project_partial(id:vec3u, lane:u32)->f32 {
    let head=op.y>=LOGITS;
    let base=(id.y+select(0u,u32(x[274u]),head))*STRIDE;
    let row=id.x*op.z;
    var total=0.0;
    for(var c=lane*4u;c<op.z;c+=256u){
        let a=load_weights(row+c);
        let k=base+op.x+c;
        total+=dot(a,vec4f(x[k],x[k+1u],x[k+2u],x[k+3u]));
    }
    return total;
}

fn store_projection(id:vec3u,value:f32) {
    let dst=id.y*select(STRIDE,248320u,op.y>=LOGITS);
    x[dst+op.y+id.x]=value;
}

@compute @workgroup_size(64)
fn project(@builtin(workgroup_id) id:vec3u, @builtin(local_invocation_index) lane:u32) {
    let value=reduce(lane,project_partial(id,lane));
    if(lane==0u){store_projection(id,value);}
}

@compute @workgroup_size(64)
fn norm(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32) {
    // All targets and the Qwen4 DFlash drafter normalize 2048 channels. Hold the
    // 32 samples per lane across the reduction, including in-place norms.
    let head=id.x*2048u+lane;
    let start=id.y*STRIDE+op.x+head;
    var sum=0.0;
    var input:array<f32,32>;
    for(var i=0u;i<32u;i++){
        let v=x[start+i*64u];
        input[i]=v;
        sum+=v*v;
    }
    let inv=inverseSqrt(reduce(lane,sum)/2048.0+1e-6);
    let dst=id.y*STRIDE+op.y+head;
    for(var i=0u;i<32u;i++){
        x[dst+i*64u]=input[i]*inv*fp(head+i*64u);
    }
}

// Only enabled on a projection immediately followed by the corresponding
// activation. The final four hyperconnection outputs are raw injection gains.
override finish_activation:bool = false;
fn write_projection(base:u32, col:u32, value:f32) {
    if (finish_activation && op.y==LOW && col<256u) {
        x[base+LOW+col]=silu(value*0.25);
    } else {
        x[base+op.y+col]=value;
    }
}

@compute @workgroup_size(64)
fn compress(@builtin(global_invocation_id) id:vec3u) {
    let i=id.y*STRIDE+LOW+id.x;
    x[i]=silu(x[i]*0.25);
}

@compute @workgroup_size(64)
fn mix_streams(@builtin(global_invocation_id) id:vec3u){
    let i=id.y*STRIDE+id.x;
    var v=0.0;
    for(var k=0u;k<4u;k++){
        let j=i+k*2048u;
        v+=x[j+NORM]*sigmoid(x[j+GATES]);
    }
    x[i+MIX]=v*0.25;
}

@compute @workgroup_size(64)
fn inject(@builtin(global_invocation_id) id:vec3u) {
    let base=id.y*STRIDE;
    let gain=2.0*sigmoid(x[base+LOW+256u+id.x/2048u]*0.25);
    x[base+STREAM+id.x]+=gain*x[base+BLOCK+id.x%2048u];
}

@compute @workgroup_size(64)
fn residual(@builtin(global_invocation_id) id:vec3u) {
    let i=id.y*STRIDE+id.x;
    x[i+STREAM]+=x[i+BLOCK];
}

// PLE at layer 1. Query and key have already been normalized per stream.
@compute @workgroup_size(64)
fn ple_gate(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let base=id.y*STRIDE;
    let start=base+id.x*2048u;
    var sum=0.0;
    for(var i=lane;i<2048u;i+=64u){sum+=x[start+NORM+i]*x[start+KEY+i];}
    let score=reduce(lane,sum)*inverseSqrt(2048.0);
    let gate=sigmoid(sign(score)*sqrt(max(abs(score),1e-6)));
    for(var i=lane;i<2048u;i+=64u){
        x[start+KEY+i]=gate*x[base+BLOCK+i];
    }
}

// Four input vectors reuse one decoded weight vector. Each component
// preserves the dot and reduction order of the one-token projection.
var<workgroup> tiles:array<vec4f,64>;
fn project_four_sum(row:u32, first:u32, lane:u32) -> vec4f {
    var total=vec4f(0.0);
    for(var c=lane*4u;c<op.z;c+=256u){
        let a=load_weights(row+c);
        let i=first*STRIDE+op.x+c;
        total+=vec4f(dot(a,activations(i)),dot(a,activations(i+STRIDE)),
                      dot(a,activations(i+2u*STRIDE)),dot(a,activations(i+3u*STRIDE)));
    }
    tiles[lane]=total;
    workgroupBarrier();
    for(var n=32u;n>0u;n>>=1u){
        if(lane<n){tiles[lane]+=tiles[lane+n];}
        workgroupBarrier();
    }
    return tiles[0];
}
@compute @workgroup_size(64)
fn project_four(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let first=id.y*4u;
    let head=op.y>=LOGITS;
    let offset=select(0u,u32(x[274u]),head);
    let count=u32(x[273u])-offset;
    let values=project_four_sum(id.x*op.z,first+offset,lane);
    if(lane==0u){
        for(var j=0u;j<4u && first+j<count;j++){
            write_projection((first+j)*select(STRIDE,248320u,head),id.x,values[j]);
        }
    }
}

// The extra row belongs to the shared expert. Offset 256 contains
// position metadata, so the gate must use its own destination.
@compute @workgroup_size(64)
fn project_router(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let v=reduce(lane,project_partial(id,lane));
    if(lane==0u){
        x[id.y*STRIDE+select(id.x,SHARED_SCALE,id.x==256u)]=v;
    }
}

@compute @workgroup_size(64)
fn project_router_four(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let first=id.y*4u;
    let v=project_four_sum(id.x*op.z,first,lane);
    if(lane==0u){
        let dst=select(id.x,SHARED_SCALE,id.x==256u);
        for(var j=0u;j<4u && first+j<u32(x[273u]);j++){
            x[(first+j)*STRIDE+dst]=v[j];
        }
    }
}
