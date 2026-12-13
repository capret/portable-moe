// One row of 248320 scores yields 128 partial maxima, then one token ID.
// Equal scores pick the lowest ID. The invalid ID propagates NaN or infinity.
const VOCAB = 248320u;
const RESULT = RESULT_OFFSETu;
// Thirty-two rows need 4,096 partial IDs. Keep them below all final IDs and routing feedback.
const PARTIAL = RESULT - 32u * 128u;
var<workgroup> winner:array<u32,64>;

fn better(base:u32,a:u32,b:u32)->u32{
    if(a==VOCAB || b==VOCAB){return VOCAB;}
    let va=x[base+a];
    let vb=x[base+b];
    if((bitcast<u32>(va)&0x7f800000u)==0x7f800000u ||
       (bitcast<u32>(vb)&0x7f800000u)==0x7f800000u){return VOCAB;}
    return select(a,b,vb>va || (vb==va && b<a));
}

@compute @workgroup_size(64)
fn argmax(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let base=LOGITS+id.y*VOCAB;
    let partial=PARTIAL+id.y*128u;
    var best=id.x*64u+lane;
    if(op.x==0u){
        for(var j=best+8192u;j<VOCAB;j+=8192u){best=better(base,best,j);}
    }else{
        best=better(base,u32(x[partial+lane]),u32(x[partial+lane+64u]));
    }
    winner[lane]=best;
    workgroupBarrier();
    for(var i=32u;i>0u;i>>=1u){
        if(lane<i){winner[lane]=better(base,winner[lane],winner[lane+i]);}
        workgroupBarrier();
    }
    if(lane==0u){x[select(partial+id.x,RESULT+id.y,op.x!=0u)]=f32(winner[0]);}
}
