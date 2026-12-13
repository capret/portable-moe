// Fast reduction for adapters with complete subgroups of 32 or 64 lanes.
// Index the original 64 partial sums by subgroup and invocation, independent
// of the implementation's mapping between local and subgroup invocation IDs.
// One shared-memory exchange handles the 32-lane stride. The remaining five
// tree steps are private to a subgroup, in the same order as reduce().
// Only invocation zero consumes the result. Each entry point calls once.
var<workgroup> pairs:array<vec2f,64>;
fn fold_pair(lane:u32,v:vec2f)->vec2f {
    pairs[lane]=v;
    workgroupBarrier();
    var total=v+pairs[lane^32u];
    total+=subgroupShuffleXor(total,16u);
    total+=subgroupShuffleXor(total,8u);
    total+=subgroupShuffleXor(total,4u);
    total+=subgroupShuffleXor(total,2u);
    total+=subgroupShuffleXor(total,1u);
    return total;
}

fn fold_scalar(lane:u32,v:f32)->f32 {
    sums[lane]=v;
    workgroupBarrier();
    var total=v+sums[lane^32u];
    total+=subgroupShuffleXor(total,16u);
    total+=subgroupShuffleXor(total,8u);
    total+=subgroupShuffleXor(total,4u);
    total+=subgroupShuffleXor(total,2u);
    total+=subgroupShuffleXor(total,1u);
    return total;
}

// The hyperconnection up projection has exactly 256 input columns.
// A group of sixteen lanes handles the four stripes of a single row.
fn rounded_products(a:vec4f,i:u32,rows:u32)->vec4f {
    // Preserve the rounding boundary between the four-wide dot and
    // the first pairwise addition when the compiler fuses operations.
    let limit=vec4f(3.402823466e38);
    return clamp(window_product(a,i,rows),-limit,limit);
}
fn hyper_pair(col:u32,lane:u32,rows:u32,first:u32)->WindowDots {
    let j=lane*4u;
    let src=first*STRIDE+op.x+j;
    let a=load_weights(col*256u+j);
    let b=load_weights(col*256u+j+128u);
    let lo=rounded_products(a,src,rows)+rounded_products(b,src+128u,rows);
    var hi=vec4f(0.);
    if(rows>4u){
        hi=rounded_products(a,src+4u*STRIDE,4u)+rounded_products(b,src+4u*STRIDE+128u,4u);
    }
    let limit=vec4f(3.402823466e38);
    return WindowDots(clamp(lo,-limit,limit),clamp(hi,-limit,limit));
}
fn hyper_fold(a:vec4f,b:vec4f)->vec4f {
    var v=a+b;
    v+=subgroupShuffleXor(v,8u);
    v+=subgroupShuffleXor(v,4u);
    v+=subgroupShuffleXor(v,2u);
    v+=subgroupShuffleXor(v,1u);
    return v;
}
fn hyper_project(col:u32,lane:u32,rows:u32,first:u32) {
    let a=hyper_pair(col,lane,rows,first);
    let b=hyper_pair(col,lane+16u,rows,first);
    let lo=hyper_fold(a.low,b.low);
    var hi=vec4f(0.);
    if(rows>4u){hi=hyper_fold(a.high,b.high);}
    if(lane==0u){store_window(col,WindowDots(lo,hi),rows>4u,first);}
}
@compute @workgroup_size(64)
fn hyper_four(@builtin(workgroup_id) id:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32) {
    hyper_project(id.x*4u+sg*2u+local/16u,local%16u,4u,0u);
}
@compute @workgroup_size(64)
fn hyper_eight(@builtin(workgroup_id) id:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32) {
    hyper_project(id.x*4u+sg*2u+local/16u,local%16u,8u,id.y*8u);
}

@compute @workgroup_size(64)
fn subgroup_gate_up(@builtin(workgroup_id) id:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32) {
    let lane=sg*32u+local;
    let pair=fold_pair(lane,gate_up_partial(id,lane));
    if(lane==0u){store_gate_up(id,pair);}
}

@compute @workgroup_size(64)
fn subgroup_down(@builtin(workgroup_id) id:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32) {
    let lane=sg*32u+local;
    let value=fold_scalar(lane,down_partial(id,lane));
    if(lane==0u){store_down(id,value);}
}

@compute @workgroup_size(64)
fn subgroup_project(@builtin(workgroup_id) id:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32) {
    let lane=sg*32u+local;
    let value=fold_scalar(lane,project_partial(id,lane));
    if(lane==0u){store_projection(id,value);}
}

// Keep each output completely inside one subgroup. Each invocation
// accumulates the same columns as two or four original logical lanes,
// then performs the identical 32,16,8,4,2,1 tree without a workgroup fence.
fn fold16(value:vec2f)->vec2f {
    var v=value;
    v+=subgroupShuffleXor(v,8u);
    v+=subgroupShuffleXor(v,4u);
    v+=subgroupShuffleXor(v,2u);
    v+=subgroupShuffleXor(v,1u);
    return v;
}
fn gate_pair(id:vec3u, lane:u32)->vec2f {
    return gate_up_partial(id,lane)+gate_up_partial(id,lane+32u);
}
fn down_pair(id:vec3u, lane:u32)->f32 {
    // Preserve the FP32 rounding boundaries of the 64-lane reduction when
    // the compiler inlines both partials and the next tree level together.
    let lo=clamp(down_partial(id,lane),-3.402823466e38,3.402823466e38);
    let hi=clamp(down_partial(id,lane+32u),-3.402823466e38,3.402823466e38);
    return clamp(lo+hi,-3.402823466e38,3.402823466e38);
}

@compute @workgroup_size(64)
fn wave32_gate_up(@builtin(workgroup_id) group:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32) {
    let lane=local%32u;
    let id=vec3u(group.x*2u+sg+local/32u,group.y,0u);
    let v=gate_pair(id,lane);
    let result=fold16(v+subgroupShuffleXor(v,16u));
    if(lane==0u){store_gate_up(id,result);}
}
@compute @workgroup_size(64)
fn wave32_down(@builtin(workgroup_id) group:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32) {
    let lane=local%32u;
    let id=vec3u(group.x*2u+sg+local/32u,group.y,0u);
    let v=down_pair(id,lane);
    let result=fold16(vec2f(v+subgroupShuffleXor(v,16u),0.0));
    if(lane==0u){store_down(id,result.x);}
}
@compute @workgroup_size(64)
fn wave16_gate_up(@builtin(workgroup_id) group:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32) {
    let lane=local%16u;
    let id=vec3u(group.x*4u+sg*2u+local/16u,group.y,0u);
    let result=fold16(gate_pair(id,lane)+gate_pair(id,lane+16u));
    if(lane==0u){store_gate_up(id,result);}
}
@compute @workgroup_size(64)
fn wave16_down(@builtin(workgroup_id) group:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32) {
    let lane=local%16u;
    let id=vec3u(group.x*4u+sg*2u+local/16u,group.y,0u);
    let result=fold16(vec2f(down_pair(id,lane)+down_pair(id,lane+16u),0.0));
    if(lane==0u){store_down(id,result.x);}
}
