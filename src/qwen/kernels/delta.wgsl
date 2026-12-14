// Each group owns 32 columns of one head. Stage four rows of Q and K
// together, keeping each lane's 128 FP32 state values private to the lane.
var<workgroup> prompt_q:array<vec4f,128>;
var<workgroup> prompt_k:array<vec4f,128>;
var<workgroup> prompt_rows:u32;
@compute @workgroup_size(32)
fn prompt_delta(@builtin(global_invocation_id) id:vec3u,@builtin(workgroup_id) group:vec3u) {
    column_delta(id,group,false,false);
}

@compute @workgroup_size(32)
fn overlap_delta(@builtin(global_invocation_id) id:vec3u,@builtin(workgroup_id) group:vec3u) {
    column_delta(id,group,false,true);
}

@compute @workgroup_size(32)
fn window_delta(@builtin(global_invocation_id) id:vec3u,@builtin(workgroup_id) group:vec3u) {
    column_delta(id,group,true,false);
}

// The single live row needs neither a row loop nor a verification journal.
// Stage its query and key once and retain the same chronological FP32 math.
@compute @workgroup_size(32)
fn greedy_delta(@builtin(global_invocation_id) id:vec3u,@builtin(workgroup_id) group:vec3u) {
    let head=group.x/4u;
    let row=DELTA+head*16384u+id.x%128u;
    let lane=id.x%32u;
    let q=QKV+head%16u*128u+lane*4u;
    let base=0u;
    prompt_q[lane]=activations(q);
    prompt_k[lane]=activations(q+2048u);
    LOAD_COLUMN
    let decay=exp(x[BA+32u+head]*fp(head));
    let beta=1.0/(1.0+exp(-x[BA+head]));
    workgroupBarrier();
    var prediction=0.0;
    PREDICT_COLUMN
    let residual=x[QKV+4096u+id.x]-clamp(decay*prediction,-3.402823466e38,3.402823466e38);
    var result=0.0;
    UPDATE_COLUMN
    x[ATTN+id.x]=result*inverseSqrt(128.0);
    SAVE_COLUMN
}

fn column_delta(id:vec3u,group:vec3u,journal:bool,overlap:bool){
    let head=group.x/4u;
    let row=DELTA+head*16384u+id.x%128u;
    LOAD_COLUMN
    let lane=id.x%32u;
    if(lane==0u){prompt_rows=segment_len();}
    let n=workgroupUniformLoad(&prompt_rows);
    var prediction=0.0;
    for(var t=0u;t<n;t++){
        let token=(segment_first()+t)*STRIDE;
        let decay=exp(x[token+BA+32u+head]*fp(head));
        let denominator=1.0+exp(-x[token+BA+head]);
        let beta=1.0/denominator;
        let base=t%4u*32u;
        if(base==0u){
            workgroupBarrier();
            for(var d=0u;d<min(n-t,4u);d++){
                let q=token+d*STRIDE+QKV+head%16u*128u+lane*4u;
                prompt_q[d*32u+lane]=activations(q);
                prompt_k[d*32u+lane]=activations(q+2048u);
            }
            workgroupBarrier();
        }
        if(!overlap || base==0u){
            prediction=0.;
            PREDICT_COLUMN
        }
        // The original loop rounds decay * prediction before subtraction.
        // Clamping to the finite FP32 range keeps that rounding boundary
        // when the compiler contracts multiply-adds in the unrolled code.
        let residual=x[token+QKV+4096u+id.x]-clamp(decay*prediction,-3.402823466e38,3.402823466e38);
        var result=0.0;
        if(overlap){
            // This row's result and the next prediction use the same
            // updated column, with independent ordered FP32 reductions.
            // Recompute at the start of each new four-row tile.
            let next=(base+32u)%128u;
            prediction=0.;
            OVERLAP_COLUMN
        }else{
            UPDATE_COLUMN
        }
        x[token+ATTN+id.x]=result*inverseSqrt(128.0);
        if(journal){
            record_delta(t,id.x,head,residual,decay,denominator);
        }
    }
    if(!journal){
        SAVE_COLUMN
    }
}
