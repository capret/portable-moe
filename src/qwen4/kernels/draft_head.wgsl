// Full head. Adjacent workgroups project the same two columns for
// different chats. Both use the original packed Q8_0 dot product.
@compute @workgroup_size(64)
fn draft_pair_full(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32) {
    let chat=id.x%2u;
    let col=id.x-chat;
    let src=(u32(x[BATCH+1u])+chat*8u)*STRIDE+MIX;
    packed_pair_dots(col,col+1u,lane,D_WIDTH,4u,true,src);
    if(lane==0u){
        let start=LOGITS+chat*D_REGION+op.y*HEAD_SHARD+col;
        for(var j=0u;j<7u;j++){
            let c=j%4u;
            x[start+j*VOCAB]=select(tiles[0][c],upper_tiles[0][c],j>=4u);
            x[start+j*VOCAB+1u]=select(other_low[0][c],other_high[0][c],j>=4u);
        }
    }
}

// One compact output row of the Q8_0 head shared by two drafts.
// Keep the scalar reduction tree of project_four_sum and packed_pair.
@compute @workgroup_size(64)
fn draft_pair(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32) {
    let index=u32(state[1u+op.y])+id.x;
    let source=(u32(state[SHORT_HEADER+index])&0x3ffffu)-op.y*HEAD_SHARD;
    let first=u32(x[BATCH+1u])*STRIDE+MIX;
    var a0=vec4f(0.);
    var a1=vec4f(0.);
    var b0=vec4f(0.);
    var b1=vec4f(0.);
    for(var k=lane*4u;k<D_WIDTH;k+=256u){
        let w=stripe_q8(source*544u+(k/256u)*68u,lane);
        let src=first+k;
        a0+=window_product(w,src,4u);
        a1+=window_product(w,src+4u*STRIDE,3u);
        b0+=window_product(w,src+8u*STRIDE,4u);
        b1+=window_product(w,src+12u*STRIDE,3u);
    }
    tiles[lane]=a0;
    upper_tiles[lane]=a1;
    other_low[lane]=b0;
    other_high[lane]=b1;
    workgroupBarrier();
    for(var n=32u;n>0u;n>>=1u){
        if(lane<n){
            tiles[lane]+=tiles[lane+n];
            upper_tiles[lane]+=upper_tiles[lane+n];
            other_low[lane]+=other_low[lane+n];
            other_high[lane]+=other_high[lane+n];
        }
        workgroupBarrier();
    }
    if(lane==0u){
        for(var j=0u;j<7u;j++){
            let dst=LOGITS+j*SHORT_ROWS+index;
            let c=j%4u;
            x[dst]=select(tiles[0][c],upper_tiles[0][c],j>=4u);
            x[dst+D_REGION]=select(other_low[0][c],other_high[0][c],j>=4u);
        }
    }
}

// One workgroup walks each chat. Each lane follows the CPU accumulation
// order for one candidate. Resolve ties by the candidate list order.
var<workgroup> walk_scores:array<f32,16>;
var<workgroup> walk_ids:array<u32,16>;
var<workgroup> walk_prev:u32;
var<workgroup> walk_bad:u32;
@compute @workgroup_size(16)
fn draft_walk(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32) {
    let base=LOGITS+id.y*D_REGION;
    let end=base+D_REGION;
    let hidden=base+7u*VOCAB;
    if(lane==0u){
        walk_prev=u32(x[end-1u]);
        walk_bad=u32(walk_prev>=VOCAB);
    }
    workgroupBarrier();
    for(var pos=0u;pos<7u;pos++){
        let pair=hidden+7u*256u+(pos*16u+lane)*2u;
        let token=x[pair+1u];
        let idx=u32(token);
        let prev=min(walk_prev,VOCAB-1u);
        let row=min(idx,VOCAB-1u)*128u;
        var score=x[pair];
        for(var c=0u;c<256u;c+=2u){
            let pair_bits=kv_words[row+c/2u];
            let lo=bitcast<f32>(pair_bits<<16u);
            let hi=bitcast<f32>(pair_bits&0xffff0000u);
            score+=x[hidden+pos*256u+c]*bf(prev*256u+c)*lo;
            score+=x[hidden+pos*256u+c+1u]*bf(prev*256u+c+1u)*hi;
        }
        walk_ids[lane]=select(VOCAB,idx,idx<VOCAB && token==f32(idx));
        walk_scores[lane]=score;
        workgroupBarrier();
        if(lane==0u){
            var best=0u;
            for(var j=0u;j<16u;j++){
                if(walk_ids[j]>=VOCAB || (bitcast<u32>(walk_scores[j])&0x7fffffffu)>=0x7f800000u){
                    walk_bad=1u;
                }
                if(walk_scores[j]>walk_scores[best]){best=j;}
            }
            var denom=0.0;
            for(var j=0u;j<16u;j++){denom+=exp(walk_scores[j]-walk_scores[best]);}
            walk_prev=walk_ids[best];
            let dst=end-15u+pos*2u;
            x[dst]=f32(select(walk_prev,VOCAB,walk_bad!=0u));
            x[dst+1u]=1.0/denom;
        }
        workgroupBarrier();
    }
}
