// Qwen gated attention uses all causal keys. Beyond the short score buffer, fold
// 64-row tiles into a running softmax with constant per-workgroup memory.
// One workgroup owns a head, one lane owns four output channels.
@compute @workgroup_size(64)
fn full_attention(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let token=id.y*STRIDE;
    if(lane==0u){values_end=u32(x[token+POSITION])+1u;}
    let count=workgroupUniformLoad(&values_end);
    let channel=lane*4u;
    let kv=id.x/QUERIES_PER_KV*256u+channel;
    var peak=-3.4e38;
    var total=0.0;
    var numerator=vec4f(0.);
    for(var base=0u;base<count;base+=64u){
        let t=base+lane;
        var score=-3.4e38;
        if(t<count){score=score_row(token,id.x,t);}
        sums[lane]=max(peak,score);
        workgroupBarrier();
        for(var n=32u;n>0u;n>>=1u){
            if(lane<n){sums[lane]=max(sums[lane],sums[lane+n]);}
            workgroupBarrier();
        }
        let next_peak=sums[0];
        let rescale=exp(peak-next_peak);
        let weight=select(0.,exp(score-next_peak),t<count);
        scores[lane]=weight;
        workgroupBarrier();
        total=total*rescale+reduce(lane,weight);
        numerator*=rescale;
        for(var j=0u;j<min(64u,count-base);j++){
            numerator+=scores[j]*full_value(token,base+j,kv);
        }
        peak=next_peak;
        workgroupBarrier();
    }
    let q=token+QKV+id.x*512u+256u+channel;
    let dst=token+ATTN+id.x*256u+channel;
    for(var j=0u;j<4u;j++){
        x[dst+j]=numerator[j]/total*sigmoid(x[q+j]);
    }
}
