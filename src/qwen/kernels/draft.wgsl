// Five Qwen4 DFlash 2 layers. A draft position has two 128-wide K/V
// heads, followed by the next position. Target attention uses other buffers.
const D_WIDTH=2048u;
const D_Q=17000u;
const D_K=20000u;
const D_ATTN=22000u;
const D_COEFF=12000u;
const D_WINDOW=DRAFT_WINDOWu;
const D_ROWS=DRAFT_KV_ROWSu;
// The private ring stays in FP16 when target pages use INT8.
const D_HALF=KV_LANES!=1u;
const D_HEAD=select(128u,64u,D_HALF);
const D_ROW=4u*D_HEAD;

// Draft rings are private, even when target pages extend into host storage.
fn draft_read(at:u32)->vec2f{
    return kv_float(kv_words[at]);
}

@compute @workgroup_size(64)
fn capture_target(@builtin(global_invocation_id) id:vec3u){
    let i=id.y*STRIDE+id.x;
    x[i+op.y]=x[i+MIX];
}

// The input and output convolutions have independent base kernels. Both
// sets of deltas come from the same projection of the normalized input.
@compute @workgroup_size(64)
fn draft_conv(@builtin(global_invocation_id) id:vec3u){
    let offset=id.y*STRIDE;
    let coeff=offset+D_COEFF+op.z*256u+id.x/16u;
    let base=op.z*4096u+id.x;
    let src=offset+op.x+id.x;
    var value=(bf(base)+x[coeff])*x[src];
    // Each eight-row draft starts a fresh convolution, even in a packed pass.
    if(id.y%8u!=0u){value+=(bf(base+D_WIDTH)+x[coeff+128u])*x[src-STRIDE];}
    let dst=offset+op.y+id.x;
    if(op.z==1u){value+=x[dst];}
    x[dst]=value;
}

@compute @workgroup_size(64)
fn draft_silu(@builtin(global_invocation_id) id:vec3u) {
    let i=id.y*STRIDE+id.x;
    x[i+op.x]=silu(x[i+op.x])*x[i+op.y];
}

// Whole-head NeoX rotation, using unscaled positions in the target sequence.
@compute @workgroup_size(64)
fn draft_rope(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32) {
    // Context ingestion spans the target rows. Draft blocks use one segment per KV binding.
    let token=(id.y+select(0u,segment_first(),op.y!=0u))*STRIDE;
    let index=token+op.x+id.x*128u+lane;
    let a=x[index];
    let b=x[index+64u];
    let inv=inverseSqrt(reduce(lane,a*a+b*b)/128.0+1e-6);
    let l=a*inv*bf(lane);
    let r=b*inv*bf(lane+64u);
    let pos=x[token+POSITION];
    let theta=pos*pow(10000000.0,-f32(lane)/64.0);
    let lo=l*cos(theta)-r*sin(theta);
    let hi=l*sin(theta)+r*cos(theta);
    if(op.x==D_K){
        if(PAGE_MAP!=0u && u32(x[token+POSITION+1u])!=op.w){return;}
        let dst=(u32(pos)%D_ROWS)*D_ROW+id.x*D_HEAD+lane;
        // Each lane already owns a NeoX pair, 64 channels apart.
        if(D_HALF){
            kv_words[dst]=kv_pack(vec2f(lo,hi));
            kv_words[dst+128u]=kv_pack(vec2f(x[index+256u],x[index+320u]));
        }else{
            kv_words[dst]=bitcast<u32>(lo);
            kv_words[dst+64u]=bitcast<u32>(hi);
            kv_words[dst+256u]=bitcast<u32>(x[index+256u]);
            kv_words[dst+320u]=bitcast<u32>(x[index+320u]);
        }
    }else{
        x[index]=lo;
        x[index+64u]=hi;
    }
}

@compute @workgroup_size(64)
fn draft_attention(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let token=(id.y+segment_first())*STRIDE;
    let end=u32(x[token+POSITION])+1u;
    let count=min(end,D_WINDOW);
    let first=end-count;
    let q=token+D_Q+id.x*128u;
    let kv=id.x/8u*D_HEAD;
    var peak=-3.4e38;
    for(var t=lane;t<count;t+=64u) {
        var sum=0.0;
        let base=((first+t)%D_ROWS)*D_ROW+kv;
        for(var c=0u;c<D_HEAD;c+=4u) {
            let k=base+c;
            let a=draft_read(k);
            let b=draft_read(k+1u);
            let d=draft_read(k+2u);
            let e=draft_read(k+3u);
            sum+=dot(activations(q+c),vec4f(a.x,b.x,d.x,e.x));
            if(D_HALF){sum+=dot(activations(q+c+64u),vec4f(a.y,b.y,d.y,e.y));}
        }
        scores[t]=sum*inverseSqrt(128.0);
        peak=max(peak,scores[t]);
    }
    sums[lane]=peak;
    workgroupBarrier();
    for(var n=32u;n>0u;n>>=1u) {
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
    var v=vec2f(0.0);
    for(var t=0u;t<count;t++) {
        let at=((first+t)%D_ROWS)*D_ROW+2u*D_HEAD+kv+lane;
        var pair=draft_read(at);
        if(!D_HALF){pair.y=draft_read(at+64u).x;}
        v+=scores[t]*pair;
    }
    let dst=token+D_ATTN+id.x*128u+lane;
    x[dst]=v.x*inv;
    x[dst+64u]=v.y*inv;
}

// Each chat has seven logit rows and one row for selection and merge scratch.
// The last 15 words of that row hold seven output pairs and the anchor.
const D_REGION=8u*VOCAB;
@compute @workgroup_size(64)
fn draft_pack(@builtin(global_invocation_id) id:vec3u) {
    // Select one block for the existing full or reduced head. Reuse its
    // logit workspace after staging the previous block's candidates.
    if(id.y==0u && id.x==0u){
        x[BATCH]=f32(op.y+8u);
        x[BATCH+1u]=f32(op.y+1u);
    }
    let row=id.y%8u;
    let base=LOGITS+(id.y/8u)*D_REGION;
    if(row>0u){
        x[base+7u*VOCAB+(row-1u)*256u+id.x]=x[(id.y+op.y)*STRIDE+op.x+id.x];
    }else if(id.x==0u){
        x[base+D_REGION-1u]=x[(id.y+op.y)*STRIDE+POSITION+2u];
    }
}

// The compact draft head borrows the full head's Q8_0 weight bindings.
// State holds the active count, each shard's first compact index, then
// the sorted original token IDs. The first draft activation is the anchor.
const SHORT_ROWS=DRAFT_ROWSu;
const SHORT_HEADER=DRAFT_HEADERu;
const HEAD_SHARD=DRAFT_SHARDu;
@compute @workgroup_size(64)
fn draft_project(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32) {
    let index=u32(state[1u+op.y])+id.x;
    let source=u32(state[SHORT_HEADER+index])-op.y*HEAD_SHARD;
    let first=id.y*4u;
    let values=project_four_sum(source*op.z,first+u32(x[BATCH+1u]),lane);
    if(lane==0u) {
        for(var j=0u;j<4u && first+j<7u;j++){
            x[LOGITS+(first+j)*SHORT_ROWS+index]=values[j];
        }
    }
}

// Keep 16 of each contiguous group of 256, then merge the sorted runs.
// Each pass preserves token order on ties. Invalid scores must reach the
// host even if the other 248319 logits in that row are finite.
var<workgroup> draft_keys:array<u32,256>;
@compute @workgroup_size(256)
fn draft_candidates(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let chat=id.y/7u;
    let row=id.y%7u;
    let logits=LOGITS+chat*D_REGION;
    let count=min(256u,op.z-id.x*256u);
    let item=id.x*256u+lane;
    let base=row*op.z+item;
    var token=f32(item);
    var value=0.0;
    if(lane<count){
        if(op.x==1u){
            // Mask every unused entry, including stale NaNs left by a
            // previous request. Restore global IDs before selector lookup.
            value=-3.402823466e38;
            token=f32(VOCAB);
            if(item<u32(state[0])){
                let entry=u32(state[SHORT_HEADER+item]);
                // Single maps have zero flags. A paired map stores each
                // chat's membership above the original 18-bit token ID.
                let flags=entry>>18u;
                if(flags==0u || (flags&(1u<<chat))!=0u){
                    value=x[logits+base];
                    token=f32(entry&0x3ffffu);
                }
            }
        }else if(op.x==0u){
            value=x[logits+base];
        }else{
            value=x[logits+op.x+2u*base];
            token=x[logits+op.x+2u*base+1u];
        }
    }
    // Map signed floats to monotonically increasing unsigned keys.
    let bits=bitcast<u32>(value);
    let magnitude=bits&0x7fffffffu;
    let order=select(0x80000000u+magnitude,0x80000000u-magnitude,bits>=0x80000000u);
    let key=select(order,0xffffffffu,magnitude>=0x7f800000u);
    draft_keys[lane]=key;
    workgroupBarrier();
    if(lane>=count){return;}
    var rank=0u;
    for(var j=0u;j<count;j++){
        let other=draft_keys[j];
        rank+=u32(other>key || (other==key && j<lane));
        if(rank>=16u){return;}
    }
    let dst=logits+op.y+((row*op.w+id.x)*16u+rank)*2u;
    x[dst]=value;
    x[dst+1u]=token;
}
