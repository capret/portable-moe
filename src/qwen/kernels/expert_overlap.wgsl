// Use the fill bindings. Only the read-only Q2_K part of a cache slot
// participates in scalar SwiGLU here. Down copies finish before any down
// projection. Cooperative matrix dispatches never write the weight buffer.
@compute @workgroup_size(64)
fn prompt_fill_and_gate(@builtin(workgroup_id) grid:vec3u,
                        @builtin(num_workgroups) size:vec3u,
                        @builtin(local_invocation_index) lane:u32) {
    if (grid.x >= 512u) {
        let unit = grid.y * (size.x - 512u) + grid.x - 512u;
        let job = unit / 128u;
        if (job < u32(x[op.x + 4u])) {
            let i = LOGITS + MOVE_OFFSETu + 2u * (u32(x[op.x + 1u]) + job);
            let src = u32(x[i]) * slot_words();
            let dst = u32(x[i + 1u]) * slot_words();
            let start = GATE_WORDS * 2u + (unit % 128u) * 64u + lane;
            for (var w = start; w < slot_words(); w += 128u * 64u) {
                expert_slots[dst + w] = weights[src + w];
            }
        }
        return;
    }
    let id=grid+vec3u(0u,u32(x[op.x]),0u);
    let task=JOBS+id.y*3u;
    let src=u32(x[task])/8u*STRIDE+MIX+4u*lane;
    let row=u32(x[task+1u])*slot_words()+id.x*168u;
    var pair=vec2f(0.0);
    for(var k=0u;k<8u;k++){
        pair+=decode_q2(row+21u*k,4u*lane,activations(src+k*256u),true);
    }
    let gate=reduce(lane,pair.x);
    let up=reduce(lane,pair.y);
    if(lane==0u){store_gate_up(id,vec2f(gate,up));}
}
