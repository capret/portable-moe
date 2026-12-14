// Test-only kernels for bitwise parity checks and controlled benchmarks.
fn window_dots(col:u32,lane:u32)->WindowDots {
    let offset=select(0u,u32(x[274u]),op.y>=LOGITS);
    let src=offset*STRIDE+op.x;
    let row=col*op.z;
    var sums8=WindowDots(vec4f(0.),vec4f(0.));
    for(var k=lane*4u;k<op.z;k+=256u){
        let w=load_weights(row+k);
        sums8.low+=window_product(w,src+k,4u);
        sums8.high+=window_product(w,src+k+4u*STRIDE,4u);
    }
    return sums8;
}

@compute @workgroup_size(64)
fn project_eight(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32) {
    let partial=window_dots(id.x,lane);
    tiles[lane]=partial.low;
    upper_tiles[lane]=partial.high;
    workgroupBarrier();
    for(var n=32u;n>0u;n>>=1u){
        if(lane<n){
            tiles[lane]+=tiles[lane+n];
            upper_tiles[lane]+=upper_tiles[lane+n];
        }
        workgroupBarrier();
    }
    if(lane==0u){store_window(id.x,WindowDots(tiles[0],upper_tiles[0]),true,0u);}
}

// Score two neighboring channels with the same activation loads.
@compute @workgroup_size(64)
fn pair_eight(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32) {
    let col=id.x*2u;
    let offset=select(0u,u32(x[274u]),op.y>=LOGITS);
    let src=offset*STRIDE+op.x;
    let row=col*op.z;
    var a0=vec4f(0.);
    var a1=vec4f(0.);
    var b0=vec4f(0.);
    var b1=vec4f(0.);
    for(var k=lane*4u;k<op.z;k+=256u){
        let a=load_weights(row+k);
        let b=load_weights(row+k+op.z);
        a0+=window_product(a,src+k,4u);
        b0+=window_product(b,src+k,4u);
        a1+=window_product(a,src+k+4u*STRIDE,4u);
        b1+=window_product(b,src+k+4u*STRIDE,4u);
    }
    tiles[lane]=a0;
    other_low[lane]=b0;
    upper_tiles[lane]=a1;
    other_high[lane]=b1;
    workgroupBarrier();
    for(var n=32u;n>0u;n>>=1u){
        if(lane<n){
            tiles[lane]+=tiles[lane+n];
            other_low[lane]+=other_low[lane+n];
            upper_tiles[lane]+=upper_tiles[lane+n];
            other_high[lane]+=other_high[lane+n];
        }
        workgroupBarrier();
    }
    if(lane==0u){
        store_window(col,WindowDots(tiles[0],upper_tiles[0]),true,0u);
        store_window(col+1u,WindowDots(other_low[0],other_high[0]),true,0u);
    }
}

// Only direct journal verification uses this step. The first target row is
// the anchor. The last prediction is the bonus token, never a proposal.
@compute @workgroup_size(1)
fn accept_prefix() {
    let width = u32(x[BATCH]);
    var keep = 1u;
    for (; keep < width; keep++) {
        if (x[RESULT + keep - 1u] != x[BATCH + 2u + keep]) { break; }
    }
    // Copy the commit length back after the token IDs and routing feedback
    // for an independent check against the host's acceptance decision.
    x[RESULT + width * op.x] = f32(keep);
    x[BATCH] = f32(keep);
}

// One group owns a 128-channel head. Keeping time sequential lets us reuse
// the original QKV storage without racing the next token's history reads.
fn probe_channel(i:u32, t:u32)->f32 {
    let h=CONV+3u*i;
    let raw=x[t*STRIDE+QKV+i];
    var sum=raw*fp(i*4u+3u);
    for(var k=0u;k<3u;k++){sum+=state[h+k]*fp(i*4u+k);}
    state[h]=state[h+1u];
    state[h+1u]=state[h+2u];
    state[h+2u]=raw;
    return silu(sum);
}

@compute @workgroup_size(64)
fn probe_conv_l2(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let i=id.x*128u+lane;
    // The loop count must be uniform for the workgroup reduction.
    for(var t=0u;t<op.x;t++){
        let a=probe_channel(i,t);
        let b=probe_channel(i+64u,t);
        var scale=1.0;
        if(id.x<32u){scale=inverseSqrt(reduce(lane,a*a+b*b)+1e-6);}
        let dst=t*STRIDE+QKV+i;
        x[dst]=a*scale;
        x[dst+64u]=b*scale;
    }
}

// Same fusion with per-lane history. Only write the last three raw inputs
// back to the live buffer, even for a long prompt.
fn probe_history(i:u32)->vec3f {
    let h=CONV+3u*i;
    return vec3f(state[h],state[h+1u],state[h+2u]);
}

fn probe_save(i:u32, v:vec3f){
    let h=CONV+3u*i;
    state[h]=v.x;
    state[h+1u]=v.y;
    state[h+2u]=v.z;
}

fn probe_filter(i:u32, history:vec3f, raw:f32)->f32 {
    var sum=raw*fp(i*4u+3u);
    for(var k=0u;k<3u;k++){sum+=history[k]*fp(i*4u+k);}
    return silu(sum);
}

// Control for the cost of serializing the per-token reductions.
@compute @workgroup_size(64)
fn probe_conv_local(@builtin(global_invocation_id) id:vec3u){
    let i=id.x;
    var history=probe_history(i);
    for(var t=0u;t<u32(x[BATCH]);t++){
        let dst=t*STRIDE+QKV+i;
        let raw=x[dst];
        x[dst]=probe_filter(i,history,raw);
        history=vec3f(history.yz,raw);
    }
    probe_save(i,history);
}

@compute @workgroup_size(64)
fn probe_conv_registers(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let i=id.x*128u+lane;
    var left=probe_history(i);
    var right=probe_history(i+64u);
    for(var t=0u;t<op.x;t++){
        let dst=t*STRIDE+QKV+i;
        let raw_a=x[dst];
        let raw_b=x[dst+64u];
        let a=probe_filter(i,left,raw_a);
        let b=probe_filter(i+64u,right,raw_b);
        left=vec3f(left.yz,raw_a);
        right=vec3f(right.yz,raw_b);
        var scale=1.0;
        if(id.x<32u){scale=inverseSqrt(reduce(lane,a*a+b*b)+1e-6);}
        x[dst]=a*scale;
        x[dst+64u]=b*scale;
    }
    probe_save(i,left);
    probe_save(i+64u,right);
}

// Save the inputs of state-changing operations during verification.
// These dispatches bind a small per-layer buffer in place of state.
@compute @workgroup_size(64)
fn save_input(@builtin(global_invocation_id) id:vec3u){
    state[op.z+id.y*op.y+id.x]=x[id.y*STRIDE+op.x+id.x];
}
@compute @workgroup_size(64)
fn restore_input(@builtin(global_invocation_id) id:vec3u){
    x[id.y*STRIDE+op.x+id.x]=state[op.z+id.y*op.y+id.x];
}

// Each lane updates one value channel. Key-major storage coalesces adjacent lanes.
@compute @workgroup_size(128)
fn reference_delta(@builtin(global_invocation_id) id:vec3u) {
    let head=id.x/128u;
    let row=DELTA+head*16384u+id.x%128u;
    for(var t=0u;t<u32(x[BATCH]);t++){
        let token=t*STRIDE;
        let q=token+QKV+head%16u*128u;
        let k=q+2048u;
        let decay=exp(x[token+BA+32u+head]*fp(head));
        let beta=sigmoid(x[token+BA+head]);
        var prediction=0.0;
        for(var j=0u;j<128u;j++){
            prediction=fma(state[row+j*128u],x[k+j],prediction);
        }
        // Explicit rounding order avoids driver-dependent contraction. This
        // scalar path reads live state directly and has no journal or tiling.
        let residual=x[token+QKV+4096u+id.x]-clamp(decay*prediction,-3.402823466e38,3.402823466e38);
        var result=0.0;
        for(var j=0u;j<128u;j++){
            let i=row+j*128u;
            let updated=fma(beta,residual*x[k+j],state[i]*decay);
            state[i]=updated;
            result=fma(updated,x[q+j],result);
        }
        x[token+ATTN+id.x]=result*inverseSqrt(128.0);
    }
}

// Text positions share the three M-RoPE coordinates. Only the first 64
// channels of each 256-wide head are rotated. K and V share a cache row.
@compute @workgroup_size(64)
fn reference_rope(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let token=id.y*STRIDE;
    let start=token+op.x+id.x*op.z;
    let pos=u32(x[token+POSITION]);
    var sum=0.0;
    for(var j=lane;j<256u;j+=64u){sum+=x[start+j]*x[start+j];}
    let inv=inverseSqrt(reduce(lane,sum)/256.0+1e-6);
    let angle=target_angle(pos,lane);
    let other=lane^32u;
    let pair=x[start+other]*fp(other)*inv;
    let first=x[start+lane]*fp(lane)*inv;
    storageBarrier();
    for(var j=lane;j<256u;j+=64u){
        var v=x[start+j]*fp(j)*inv;
        if(j<64u){v=first*cos(angle)+select(-pair,pair,j>=32u)*sin(angle);}
        if(op.z==256u){
            let dst=pos*1024u+id.x*256u+j;
            state[dst]=v;
            state[dst+512u]=x[start+512u+j];
        }else{
            x[start+j]=v;
        }
    }
}

@compute @workgroup_size(64)
fn reference_attention(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let token=id.y*STRIDE;
    let count=u32(x[token+POSITION])+1u;
    let q=token+QKV+id.x*512u;
    let kv=(id.x/8u)*256u;
    var peak=-3.4e38;
    for(var t=lane;t<count;t+=64u){
        var sum=0.0;
        for(var j=0u;j<256u;j++){sum+=state[t*1024u+kv+j]*x[q+j];}
        scores[t]=sum/16.0;
        peak=max(peak,scores[t]);
    }
    sums[lane]=peak;
    workgroupBarrier();
    for(var n=32u;n>0u;n>>=1u){
        if(lane<n){sums[lane]=max(sums[lane],sums[lane+n]);}
        workgroupBarrier();
    }
    peak=sums[0];
    workgroupBarrier();
    var total=0.0;
    for(var t=lane;t<count;t+=64u){
        scores[t]=exp(scores[t]-peak);
        total+=scores[t];
    }
    let inv=1.0/reduce(lane,total);
    for(var j=lane;j<256u;j+=64u){
        var val=0.0;
        for(var t=0u;t<count;t++){val+=scores[t]*state[t*1024u+kv+512u+j];}
        x[token+ATTN+id.x*256u+j]=val*inv*sigmoid(x[q+256u+j]);
    }
}
