// Layer-local storage is either three convolution taps and the FP32
// DeltaNet matrices, or a causal [position, K/V, head, channel] cache.
@group(0) @binding(0) var<storage,read> weights:array<u32>;
@group(0) @binding(2) var<storage,read_write> state:array<f32>;

@compute @workgroup_size(64)
fn conv(@builtin(global_invocation_id) id:vec3u){
    let i=id.x;
    let tap=3u*i;
    let raw=x[QKV+i];
    var sum=raw*fp(4u*i+3u);
    for(var t=0u;t<3u;t++){sum+=state[tap+t]*fp(4u*i+t);}
    state[tap]=state[tap+1u];
    state[tap+1u]=state[tap+2u];
    state[tap+2u]=raw;
    x[QKV+i]=silu(sum);
}

@compute @workgroup_size(48)
fn time_step(@builtin(local_invocation_index) i:u32){
    let a=x[ALPHA+i]+fp(i);
    x[ALPHA+i]=max(a,0.)+log(1.+exp(-abs(a)));
}

// One lane owns one column across both the prediction and state update.
// The GGUF stores interleaved value heads for each group of key heads.
@compute @workgroup_size(128)
fn delta(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let head=id.x;
    let channel=head*128u+lane;
    let q=QKV+head%16u*128u;
    let k=q+2048u;
    let base=DELTA+head*16384u+lane;
    let decay=exp(x[ALPHA+head]*fp(head));
    var pred=0.;
    for(var i=0u;i<128u;i++){
        pred+=state[base+128u*i]*x[k+i];
    }
    let residual=(x[QKV+4096u+channel]-decay*pred)*sigmoid(x[BETA+head]);
    var result=0.;
    for(var i=0u;i<128u;i++){
        let at=base+128u*i;
        let value=state[at]*decay+residual*x[k+i];
        state[at]=value;
        result+=value*x[q+i];
    }
    x[ATTN+channel]=result*inverseSqrt(128.);
}

@compute @workgroup_size(64)
fn norm_gate(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let c=id.x*128u+lane;
    let a=x[ATTN+c];
    let b=x[ATTN+c+64u];
    let inv=inverseSqrt(reduce(lane,a*a+b*b)/128.+1e-6);
    x[ATTN+c]=a*inv*fp(lane)*silu(x[Z+c]);
    x[ATTN+c+64u]=b*inv*fp(lane+64u)*silu(x[Z+c+64u]);
}

@compute @workgroup_size(64)
fn rope(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let key=op.x!=0u;
    let start=select(QKV+id.x*512u,KEY+id.x*256u,key);
    let pos=u32(x[POSITION]);
    var sum=0.;
    for(var j=lane;j<256u;j+=64u){sum+=x[start+j]*x[start+j];}
    let inv=inverseSqrt(reduce(lane,sum)/256.+1e-6);
    let angle=target_angle(pos,lane);
    let other=lane^32u;
    let pair=x[start+other]*fp(other)*inv;
    let first=x[start+lane]*fp(lane)*inv;
    storageBarrier();
    for(var j=lane;j<256u;j+=64u){
        var v=x[start+j]*fp(j)*inv;
        if(j<64u){v=first*cos(angle)+select(-pair,pair,j>=32u)*sin(angle);}
        if(key){
            let at=pos*2048u+id.x*256u+j;
            state[at]=v;
            state[at+1024u]=x[start+1024u+j];
        }else{
            x[start+j]=v;
        }
    }
}

const QUERIES_PER_KV=6u;
var<workgroup> values_end:u32;
var<workgroup> scores:array<f32,64>;

fn score_row(token:u32,head:u32,t:u32)->f32 {
    let q=token+QKV+head*512u;
    let k=t*2048u+head/QUERIES_PER_KV*256u;
    var score=0.;
    for(var i=0u;i<256u;i++){score+=state[k+i]*x[q+i];}
    return score/16.;
}

fn full_value(token:u32,t:u32,channel:u32)->vec4f {
    let at=t*2048u+1024u+channel;
    return vec4f(state[at],state[at+1u],state[at+2u],state[at+3u]);
}
