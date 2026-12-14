// Map each output to 32 subgroup lanes. A lane accumulates both halves
// of the original 64-lane tree without an inter-subgroup barrier.
fn stripe_fold(lo:vec4f,hi:vec4f)->vec4f {
    var v = lo+hi;
    v+=subgroupShuffleXor(v,16u);
    v+=subgroupShuffleXor(v,8u);
    v+=subgroupShuffleXor(v,4u);
    v+=subgroupShuffleXor(v,2u);
    v+=subgroupShuffleXor(v,1u);
    return v;
}

fn stripe_dot(col:u32,lane:u32,width:u32) {
    let head = op.y>=LOGITS;
    let src = select(0u,u32(x[274u]),head)*STRIDE+op.x+lane*4u;
    let base = col*(width/64u*17u);
    var lo = vec4f(0.);
    var hi = vec4f(0.);
    for(var k=0u;k<width/256u;k++){
        let w = base+k*68u;
        let a = stripe_q8(w,lane);
        let b = stripe_q8(w,lane+32u);
        let i = src+k*256u;
        lo += window_product(a,i,1u);
        hi += window_product(b,i+128u,1u);
    }
    let v = stripe_fold(lo,hi);
    if(lane==0u){write_projection(0u,col,v.x);}
}
@compute @workgroup_size(64)
fn stripe_2048_1(@builtin(workgroup_id) group:vec3u,
   @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32) {
    stripe_dot(group.x*2u+sg+local/32u,local%32u,2048u);
}
@compute @workgroup_size(64)
fn stripe_4096_1(@builtin(workgroup_id) group:vec3u,
   @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32) {
    stripe_dot(group.x*2u+sg+local/32u,local%32u,4096u);
}

// BF16 recurrent coefficients have only 64 output channels.
@compute @workgroup_size(64)
fn stripe_beta_one(@builtin(workgroup_id) group:vec3u,
   @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32) {
    let col=group.x*2u+sg+local/32u;
    let lane=local%32u;
    var lo=0.;
    var hi=0.;
    for(var k=0u;k<8u;k++){
        let j=k*256u+lane*4u;
        let p=col*2048u+j;
        let a=vec4f(bf(p),bf(p+1u),bf(p+2u),bf(p+3u));
        let b=vec4f(bf(p+128u),bf(p+129u),bf(p+130u),bf(p+131u));
        lo+=dot(a,activations(op.x+j));
        hi+=dot(b,activations(op.x+j+128u));
    }
    let v=stripe_fold(vec4f(lo),vec4f(hi));
    if(lane==0u){write_projection(0u,col,v.x);}
}

// All 257 router rows have 2048 FP32 weights, including the shared
// expert. A single cross-subgroup exchange preserves the reduction tree.
fn stripe_router(id:vec3u,lane:u32,rows:u32){
    let first=id.y*rows;
    var v=vec4f(0.);
    for(var k=0u;k<8u;k++){
        let off=k*256u+lane*4u;
        let j=id.x*2048u+off;
        let a=vec4f(fp(j),fp(j+1u),fp(j+2u),fp(j+3u));
        v+=window_product(a,first*STRIDE+op.x+off,rows);
    }
    tiles[lane]=v;
    workgroupBarrier();
    let values=stripe_fold(v,tiles[lane^32u]);
    if(lane==0u){
        let dst=select(id.x,SHARED_SCALE,id.x==256u);
        for(var i=0u;i<rows && first+i<u32(x[273u]);i++){
            x[(first+i)*STRIDE+dst]=values[i];
        }
    }
}
@compute @workgroup_size(64)
fn stripe_router_one(@builtin(workgroup_id) id:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32) {
    stripe_router(id,sg*32u+local,1u);
}
@compute @workgroup_size(64)
fn stripe_router_four(@builtin(workgroup_id) id:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32) {
    stripe_router(id,sg*32u+local,4u);
}

// Exchange the upper 32 partial sums once. Each shuffle then follows
// the same reduction tree as the shared-memory implementation.
var<workgroup> exchange:array<PairSums,32>;
fn stripe_reduce(v:PairSums,lane:u32,eight:bool)->PairSums {
    if(lane>=32u){exchange[lane-32u]=v;}
    workgroupBarrier();
    let other=exchange[lane%32u];
    var result:PairSums;
    result.a.low=stripe_fold(v.a.low,other.a.low);
    result.b.low=stripe_fold(v.b.low,other.b.low);
    if(eight){
        result.a.high=stripe_fold(v.a.high,other.a.high);
        result.b.high=stripe_fold(v.b.high,other.b.high);
    }
    return result;
}
fn stripe_window(id:vec3u,sg:u32,local:u32,width:u32,rows:u32) {
    let lane=sg*32u+local;
    let col=id.x*2u;
    let first=id.y*8u;
    let offset=select(0u,u32(x[274u]),op.y>=LOGITS);
    let src=(offset+first)*STRIDE+op.x;
    let v=pair_sums(col,col+1u,lane,width,4u,rows==8u,src);
    let value=stripe_reduce(v,lane,rows==8u);
    if(lane==0u){
        store_window(col,value.a,rows==8u,first);
        store_window(col+1u,value.b,rows==8u,first);
    }
}
fn stripe_shared(id:vec3u,lane:u32,rows:u32){
    let first=id.y*rows;
    let v=pair_sums(id.x,id.x+512u,lane,2048u,rows,false,first*STRIDE+op.x);
    let result=stripe_reduce(v,lane,false);
    if(lane==0u){
        let count=min(rows,u32(x[273u])-first);
        for(var i=0u;i<count;i++){
            x[(first+i)*STRIDE+SHARED_MIX+id.x]=silu(result.a.low[i])*result.b.low[i];
        }
    }
}
@compute @workgroup_size(64)
fn stripe_shared_one(@builtin(workgroup_id) id:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32){
    stripe_shared(id,sg*32u+local,1u);
}
@compute @workgroup_size(64)
fn stripe_shared_four(@builtin(workgroup_id) id:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32){
    stripe_shared(id,sg*32u+local,4u);
}
@compute @workgroup_size(64)
fn stripe_2048_4(@builtin(workgroup_id) id:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32){
    stripe_window(id,sg,local,2048u,4u);
}
@compute @workgroup_size(64)
fn stripe_2048_8(@builtin(workgroup_id) id:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32){
    stripe_window(id,sg,local,2048u,8u);
}
@compute @workgroup_size(64)
fn stripe_4096_4(@builtin(workgroup_id) id:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32){
    stripe_window(id,sg,local,4096u,4u);
}
