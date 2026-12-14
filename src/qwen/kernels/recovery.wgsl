// Recurrent layers append eight updates after the live histories and matrix.
// Each row contains raw convolution input, normalized K, residual, decay
// and the sigmoid denominator. Only layer one needs the extra PLE inputs.
const MATRIX_WORDS=32u*128u*128u;
const JOURNAL=DELTA+MATRIX_WORDS;
const SAVED_K=8192u;
const SAVED_RESIDUAL=SAVED_K+2048u;
const SAVED_DECAY=SAVED_RESIDUAL+4096u;
const SAVED_DENOM=SAVED_DECAY+32u;
const UPDATE_WORDS=SAVED_DENOM+32u;
const PLE_JOURNAL=JOURNAL+8u*UPDATE_WORDS;

// One writer per key, value channel and head. Verification never
// overwrites live state until the accepted prefix is known.
fn record_delta(t:u32,channel:u32,head:u32,residual:f32,decay:f32,denominator:f32){
    let dst=JOURNAL+t*UPDATE_WORDS;
    if(channel<2048u){state[dst+SAVED_K+channel]=x[(segment_first()+t)*STRIDE+QKV+2048u+channel];}
    state[dst+SAVED_RESIDUAL+channel]=residual;
    if(channel%128u==0u){
        state[dst+SAVED_DECAY+head]=decay;
        state[dst+SAVED_DENOM+head]=denominator;
    }
}

// Only this invocation ever accesses the history of channel i.
@compute @workgroup_size(64)
fn verify_conv(@builtin(global_invocation_id) id:vec3u){
    let i=id.x;
    let start=CONV+3u*i;
    var history=vec3f(state[start],state[start+1u],state[start+2u]);
    for(var t=0u;t<segment_len();t++){
        let j=(segment_first()+t)*STRIDE+QKV+i;
        let raw=x[j];
        state[JOURNAL+t*UPDATE_WORDS+i]=raw;
        var sum=raw*fp(i*4u+3u);
        for(var k=0u;k<3u;k++){sum+=history[k]*fp(i*4u+k);}
        history=vec3f(history.yz,raw);
        x[j]=silu(sum);
    }
}

@compute @workgroup_size(64)
fn verify_ple(@builtin(global_invocation_id) id:vec3u){
    let i=id.x;
    for(var t=0u;t<segment_len();t++){
        let j=(segment_first()+t)*STRIDE+i;
        let raw=x[j+NORM];
        state[PLE_JOURNAL+t*8192u+i]=raw;
        var sum=bf(4u*i+3u)*raw;
        for(var k=0u;k<3u;k++){
            let src=t+3u*k;
            var value:f32;
            if(src<9u){value=state[i*9u+src];}
            else{value=x[(segment_first()+src-9u)*STRIDE+i+NORM];}
            sum+=bf(4u*i+k)*value;
        }
        x[j+STREAM]+=x[j+KEY]+silu(sum);
    }
}

// One dispatch per recurrent layer once the prefix length is known. Each
// lane advances one matrix element or shifts one channel's entire history.
@compute @workgroup_size(128)
fn commit_prefix(@builtin(global_invocation_id) id:vec3u){
    // op.w indexes the committed length by physical slot, independent of binding order.
    let n=u32(x[BATCH+op.w]);
    if(id.x<MATRIX_WORDS){
        let head=id.x/16384u;
        let col=id.x%128u;
        let key=(head%16u)*128u+id.x/128u%128u;
        var value=state[DELTA+id.x];
        for(var t=0u;t<n;t++){
            let src=JOURNAL+t*UPDATE_WORDS;
            let decay=state[src+SAVED_DECAY+head];
            let beta=1.0/state[src+SAVED_DENOM+head];
            let residual=state[src+SAVED_RESIDUAL+head*128u+col];
            // Keep DeltaNet's original chronological FP32 update order.
            value=delta_update(value,decay,beta,residual,state[src+SAVED_K+key]);
        }
        state[DELTA+id.x]=value;
        return;
    }
    let ple=id.x>=MATRIX_WORDS+8192u;
    let channel=(id.x-MATRIX_WORDS)%8192u;
    let len=select(3u,9u,ple);
    let base=select(CONV,0u,ple)+len*channel;
    let tape=select(JOURNAL,PLE_JOURNAL,ple);
    let stride=select(UPDATE_WORDS,8192u,ple);
    // Ascending order keeps unread entries intact when n < len.
    for(var j=0u;j<len;j++){
        let src=j+n;
        if(src<len){state[base+j]=state[base+src];}
        else{state[base+j]=state[tape+(src-len)*stride+channel];}
    }
}
