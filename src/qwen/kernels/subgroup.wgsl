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
fn hyper_one(@builtin(workgroup_id) id:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32) {
    let col=id.x*4u+sg*2u+local/16u;
    let lane=local%16u;
    let a=hyper_pair(col,lane,1u,0u);
    let b=hyper_pair(col,lane+16u,1u,0u);
    let value=hyper_fold(a.low,b.low);
    if(lane==0u){write_projection(0u,col,value.x);}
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

// Direct dispatches bind zero. Indirect prompt and verification waves
// pass the job-list offset through their header, including partial waves.
fn expert_job(y:u32)->u32 {
    if(op.x!=0u){return y+u32(x[op.x]);}
    return y;
}

// Four logical lanes per invocation. c and c+64 share the same packed
// word and FP16 factors. Keep both halves of each FP32 tree independent.
fn q2_planes(block:u32,c:u32)->mat2x4f {
    let factors=weights[block+20u];
    let scale=get_byte(block*4u+c/16u);
    let next=get_byte(block*4u+c/16u+4u);
    let qs=weights[block+4u+c/128u*8u+c%32u/4u];
    return mat2x4f(q2_components(factors,scale,qs,c),
                   q2_components(factors,next,qs,c+64u));
}
fn plane_dots(block:u32,c:u32,src:u32)->vec4f {
    let a=activations(src);
    let b=activations(src+64u);
    let g=q2_planes(block,c);
    let u=q2_planes(block+GATE_WORDS,c);
    return vec4f(dot(g[0],a),dot(u[0],a),dot(g[1],b),dot(u[1],b));
}
fn packed_gate(id:vec3u,lane:u32)->vec2f {
    let job=JOBS+3u*id.y;
    let row=u32(x[job+1u])*slot_words()+id.x*168u;
    let c=lane*4u;
    let src=u32(x[job])/8u*STRIDE+MIX+c;
    var lo=vec4f(0.);
    var hi=vec4f(0.);
    for(var k=0u;k<8u;k++) {
        let i=src+k*256u;
        let block=row+k*21u;
        lo+=plane_dots(block,c,i);
        hi+=plane_dots(block,c+128u,i+128u);
    }
    let limit=vec4f(3.402823466e38);
    let pair=clamp(clamp(lo,-limit,limit)+clamp(hi,-limit,limit),-limit,limit);
    return pair.xy+pair.zw;
}
@compute @workgroup_size(64)
fn packed_gate_up(@builtin(workgroup_id) group:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32) {
    let lane=local%16u;
    let id=vec3u(group.x*4u+sg*2u+local/16u,expert_job(group.y),0u);
    let result=fold16(packed_gate(id,lane));
    if(lane==0u){store_gate_up(id,result);}
}

// Each lane consumes four groups of four down weights per
// block. Accumulate the two blocks before reducing the original
// 64 logical lanes in strides 32, 16, 8, 4, 2, 1. The clamps preserve
// the FP32 rounding boundaries between levels of the reduction.
fn down_partials(row:u32,src:u32,lane:u32)->vec4f {
    let limit=vec4f(3.402823466e38);
    var accum=vec4f(0.);
    for(var k=0u;k<2u;k++){
        let r=row+k*down_bytes();
        let i=src+k*256u;
        let c=lane*4u;
        accum.x+=dot_down(r,c,activations(i));
        accum.y+=dot_down(r,c+64u,activations(i+64u));
        accum.z+=dot_down(r,c+128u,activations(i+128u));
        accum.w+=dot_down(r,c+192u,activations(i+192u));
    }
    return clamp(accum,-limit,limit);
}
@compute @workgroup_size(64)
fn packed_down(@builtin(workgroup_id) group:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32) {
    let lane=local%8u;
    let id=vec3u(group.x*8u+sg*4u+local/8u,expert_job(group.y),0u);
    let job=JOBS+id.y*3u;
    let assignment=u32(x[job]);
    let src=assignment/8u*STRIDE+HIDDEN+assignment%8u*512u+lane*4u;
    let row=(u32(x[job+1u])*slot_words()+GATE_WORDS*2u)*4u+id.x*2u*down_bytes();
    let lo=down_partials(row,src,lane);
    let hi=down_partials(row,src+32u,lane+8u);
    let lim=vec2f(3.402823466e38);
    let a=clamp(lo.xy+lo.zw,-lim,lim);
    let b=clamp(hi.xy+hi.zw,-lim,lim);
    var v=clamp(a.x+a.y,-lim.x,lim.x)+clamp(b.x+b.y,-lim.x,lim.x);
    v+=subgroupShuffleXor(v,4u);
    v+=subgroupShuffleXor(v,2u);
    v+=subgroupShuffleXor(v,1u);
    if(lane==0u){write_down(id.x,job,v);}
}

// Fuse the up projection with stream mixing. The four sets of 16 lanes
// handle the four gates for one channel, consuming each input in the
// original stream order. Keep the gates local to the workgroup.
var<workgroup> stream_gates:array<WindowDots,4>;
fn projected_mix(id:vec3u,sg:u32,local:u32,rows:u32) {
    let stream=sg*2u+local/16u;
    let lane=local%16u;
    let first=id.y*rows;
    let col=stream*2048u+id.x;
    let a=hyper_pair(col,lane,rows,first);
    let b=hyper_pair(col,lane+16u,rows,first);
    let lo=hyper_fold(a.low,b.low);
    var hi=vec4f(0.);
    if(rows>4u){hi=hyper_fold(a.high,b.high);}
    if(lane==0u){stream_gates[stream]=WindowDots(lo,hi);}
    workgroupBarrier();
    if(stream==0u && lane<rows && first+lane<u32(x[273u])){
        let idx=(first+lane)*STRIDE+id.x;
        var value=0.;
        for(var k=0u;k<4u;k++){
            let g=stream_gates[k];
            let gate=select(g.low[lane%4u],g.high[lane%4u],lane>=4u);
            value+=x[idx+NORM+k*2048u]*sigmoid(gate);
        }
        x[idx+MIX]=value*0.25;
    }
}
@compute @workgroup_size(64)
fn hyper_mix_1(@builtin(workgroup_id) id:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32){
    projected_mix(id,sg,local,1u);
}
@compute @workgroup_size(64)
fn hyper_mix_4(@builtin(workgroup_id) id:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32){
    projected_mix(id,sg,local,4u);
}
@compute @workgroup_size(64)
fn hyper_mix_8(@builtin(workgroup_id) id:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32){
    projected_mix(id,sg,local,8u);
}
