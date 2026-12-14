// Qwen4 sparse attention. A completed four-token pool contributes all
// four rows or none. The last zero to three tokens always remain visible.
const INDEX_ROWS = QSA_CONTEXTu;
const POOLS = INDEX_ROWS / 4u;
const KEEP = 512u;
const RAW_KEYS = KV_TARGET_WORDSu;
const POOL_KEYS = RAW_KEYS + INDEX_ROWS * 128u;
// Per-token workspace after the attention output, before PLE. Long pool
// lists get their own tail in the shared allocation, clear of expert jobs.
const SELECTED = 48000u;
const POOL_SCORES = QSA_SCORE_OFFSETu;
const POOL_STRIDE = QSA_SCORE_STEPu;

fn raw_offset(token:u32,pos:u32)->u32 {
    if(PAGE_MAP==0u && KV_HOST_START==0u){return RAW_KEYS+pos*128u;}
    return kv_page_base(token,pos)+KV_PAGE+(pos%64u)*128u;
}
fn pooled_offset(token:u32,pool:u32)->u32 {
    if(PAGE_MAP==0u && KV_HOST_START==0u){return POOL_KEYS+pool;}
    return kv_page_base(token,pool*4u)+KV_PAGE+64u*128u+pool%16u;
}
const KEY_STRIDE=select(POOLS,16u,PAGE_MAP!=0u || KV_HOST_START!=0u);

@compute @workgroup_size(64)
fn qsa_store(@builtin(global_invocation_id) id:vec3u) {
    let token=id.y*STRIDE;
    let pos=u32(x[token+POSITION]);
    kv_store(raw_offset(token,pos)+id.x,bitcast<u32>(x[token+op.x+id.x]));
}

// Normalize all 128 channels. Text M-RoPE rotates the first 32 pairs.
fn index_norm(v:vec2f, lane:u32, pos:u32)->vec2f {
    let inv=inverseSqrt(reduce(lane,dot(v,v))/128.0+1e-6);
    let w=v*vec2f(fp(lane),fp(lane+64u))*inv;
    let angle=target_angle(pos,lane);
    sums[lane]=w.x;
    workgroupBarrier();
    let pair=sums[lane^32u];
    workgroupBarrier();
    return vec2f(w.x*cos(angle)+select(-pair,pair,lane>=32u)*sin(angle),w.y);
}

var<workgroup> qsa_count:u32;
fn complete_pools(token:u32,lane:u32)->u32 {
    if(lane==0u){qsa_count=(u32(x[token+POSITION])+1u)/4u;}
    return workgroupUniformLoad(&qsa_count);
}

@compute @workgroup_size(64)
fn qsa_pool(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32) {
    let token=id.y*STRIDE;
    if(lane==0u){qsa_count=u32(x[token+POSITION]);}
    let pos=workgroupUniformLoad(&qsa_count);
    if(pos%4u!=3u){return;}
    let first=pos-3u;
    var v=vec2f(0.0);
    for(var i=0u;i<4u;i++){
        let at=raw_offset(token,first+i)+lane;
        v+=vec2f(bitcast<f32>(kv_load(at)),bitcast<f32>(kv_load(at+64u)));
    }
    let k=index_norm(v*0.25,lane,first);
    let dst=pooled_offset(token,first/4u)+lane*KEY_STRIDE;
    kv_store(dst,bitcast<u32>(k.x));
    kv_store(dst+64u*KEY_STRIDE,bitcast<u32>(k.y));
}

@compute @workgroup_size(64)
fn qsa_query(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32) {
    let token=id.y*STRIDE;
    if(complete_pools(token,lane)<=KEEP){return;}
    let src=token+op.x+id.x*128u+lane;
    let v=index_norm(vec2f(x[src],x[src+64u]),lane,u32(x[token+POSITION]));
    x[src]=v.x;
    x[src+64u]=v.y;
}

// Neighboring lanes score consecutive pools. Each pooled key is read once
// for four query heads. The common positive scale does not affect ranking.
@compute @workgroup_size(64)
fn qsa_score(@builtin(global_invocation_id) id:vec3u) {
    let token=id.y*STRIDE;
    let pools=(u32(x[token+POSITION])+1u)/4u;
    if(pools<=KEEP || id.x>=pools){return;}
    var dots=vec4f(0.0);
    let key=pooled_offset(token,id.x);
    for(var j=0u;j<128u;j++){
        let q=token+op.x+j;
        let k=bitcast<f32>(kv_load(key+j*KEY_STRIDE));
        dots+=k*vec4f(x[q],x[q+128u],x[q+256u],x[q+384u]);
    }
    x[POOL_SCORES+id.y*POOL_STRIDE+id.x]=dot(max(dots,vec4f(0.0)),vec4f(1.0));
}

// Four consecutive rows of a single prompt share the pooled keys.
// Only the single-sequence contiguous layout uses this entry point.
fn query_heads(i:u32)->vec4f {
    return vec4f(x[i],x[i+128u],x[i+256u],x[i+384u]);
}
@compute @workgroup_size(64)
fn qsa_four(@builtin(global_invocation_id) id:vec3u) {
    let token=id.y*(4u*STRIDE);
    let key=pooled_offset(token,id.x);
    var pools:vec4u;
    for(var i=0u;i<4u;i++){
        pools[i]=(u32(x[token+i*STRIDE+POSITION])+1u)/4u;
    }
    let last=max(max(pools.x,pools.y),max(pools.z,pools.w));
    if(last<=KEEP || id.x>=last){return;}
    var a=vec4f(0.);
    var b=vec4f(0.);
    var c=vec4f(0.);
    var d=vec4f(0.);
    for(var j=0u;j<128u;j++){
        let q=token+op.x+j;
        let k=bitcast<f32>(kv_load(key+j*KEY_STRIDE));
        a+=k*query_heads(q);
        b+=k*query_heads(q+STRIDE);
        c+=k*query_heads(q+2u*STRIDE);
        d+=k*query_heads(q+3u*STRIDE);
    }
    let dst=POOL_SCORES+id.y*(4u*POOL_STRIDE)+id.x;
    if(id.x<pools.x && pools.x>KEEP){x[dst]=dot(max(a,vec4f(0.)),vec4f(1.));}
    if(id.x<pools.y && pools.y>KEEP){x[dst+POOL_STRIDE]=dot(max(b,vec4f(0.)),vec4f(1.));}
    if(id.x<pools.z && pools.z>KEEP){x[dst+2u*POOL_STRIDE]=dot(max(c,vec4f(0.)),vec4f(1.));}
    if(id.x<pools.w && pools.w>KEEP){x[dst+3u*POOL_STRIDE]=dot(max(d,vec4f(0.)),vec4f(1.));}
}

// Positive IEEE-754 scores sort as unsigned integers. Four histogram
// passes find the 512th score. A final stable compaction emits the selected
// pool IDs in sequence order, keeping earlier pools first on equal scores.
var<workgroup> qsa_bins:array<atomic<u32>,256>;
var<workgroup> qsa_prefix:u32;
var<workgroup> qsa_needed:u32;
var<workgroup> qsa_offsets:array<vec2u,256>;
var<workgroup> qsa_chunks:array<vec2u,16>;
const PER_LANE=(POOLS+255u)/256u;
// Bound thread-local storage even when the model declares millions of rows.
const LOCAL_KEYS=min(PER_LANE,32u);

@compute @workgroup_size(256)
fn qsa_select(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32) {
    let token=id.y*STRIDE;
    let pools=complete_pools(token,lane);
    if(pools<=KEEP){return;}
    let first=lane*PER_LANE;
    let base=POOL_SCORES+id.y*POOL_STRIDE+first;
    var keys:array<u32,LOCAL_KEYS>;
    let n=min(PER_LANE,max(first,pools)-first);
    if(PER_LANE<=LOCAL_KEYS){
        for(var j=0u;j<n;j++){
            keys[j]=bitcast<u32>(x[base+j]);
        }
    }
    if(lane==0u){qsa_prefix=0u;qsa_needed=KEEP;}
    var mask=0u;
    for(var step=0u;step<4u;step++){
        let shift=24u-step*8u;
        atomicStore(&qsa_bins[lane],0u);
        workgroupBarrier();
        for(var j=0u;j<n;j++){
            var key:u32;
            if(PER_LANE<=LOCAL_KEYS){key=keys[j];}else{key=bitcast<u32>(x[base+j]);}
            if((key&mask)==qsa_prefix){
                atomicAdd(&qsa_bins[(key>>shift)&255u],1u);
            }
        }
        workgroupBarrier();
        // Locate the cutoff in parallel. Exactly one bin contains the
        // remaining rank. Keep the counts in u32 even on very long inputs.
        let freq=atomicLoad(&qsa_bins[lane]);
        let need=qsa_needed;
        if(lane<16u){
            var chunk=0u;
            for(var j=0u;j<16u;j++){chunk+=atomicLoad(&qsa_bins[lane*16u+j]);}
            qsa_chunks[lane].x=chunk;
        }
        workgroupBarrier();
        var higher=0u;
        for(var i=lane/16u+1u;i<16u;i++){higher+=qsa_chunks[i].x;}
        for(var j=lane+1u;j<(lane/16u+1u)*16u;j++){higher+=atomicLoad(&qsa_bins[j]);}
        if(higher<need && higher+freq>=need){
            qsa_prefix|=lane<<shift;
            qsa_needed=need-higher;
        }
        mask|=255u<<shift;
        workgroupBarrier();
    }
    // More than 65,535 pools can tie at the cutoff.
    var counts=vec2u(0u);
    for(var j=0u;j<n;j++){
        var key:u32;
        if(PER_LANE<=LOCAL_KEYS){key=keys[j];}else{key=bitcast<u32>(x[base+j]);}
        counts+=vec2u(u32(key>qsa_prefix),u32(key==qsa_prefix));
    }
    qsa_offsets[lane]=counts;
    workgroupBarrier();
    if(lane<16u){
        var sum=vec2u(0u);
        for(var i=0u;i<16u;i++){sum+=qsa_offsets[lane*16u+i];}
        qsa_chunks[lane]=sum;
    }
    workgroupBarrier();
    var prior=vec2u(0u);
    for(var i=0u;i<lane/16u;i++){prior+=qsa_chunks[i];}
    for(var i=lane/16u*16u;i<lane;i++){prior+=qsa_offsets[i];}
    var ties=prior.y;
    var dst=token+SELECTED+prior.x+min(ties,qsa_needed);
    for(var j=0u;j<n;j++){
        var key:u32;
        if(PER_LANE<=LOCAL_KEYS){key=keys[j];}else{key=bitcast<u32>(x[base+j]);}
        let equal=key==qsa_prefix;
        if(key>qsa_prefix || (equal && ties<qsa_needed)){
            x[dst]=f32(first+j);
            if(KV_HOST_START!=0u && PAGE_MAP!=0u){
                // One of every 16 selected four-token pools. Stagger the
                // phase across layers, then rotate it on each sampled step.
                let phase=u32(x[token+POSITION+3u]);
                let rank=dst-token-SELECTED;
                if(phase>0u && rank%16u==(phase+op.x*7u-1u)%16u){
                    let sample=token+KV_SAMPLE_STARTu+op.x*32u+rank/16u;
                    x[sample]=f32((first+j)/16u);
                }
            }
            dst++;
        }
        ties+=select(0u,1u,equal);
    }
}

fn visible_count(count:u32)->u32 {
    return min(count,KEEP*4u+count%4u);
}

fn visible_row(token:u32,count:u32,row:u32)->u32 {
    if(count/4u<=KEEP){return row;}
    if(row>=KEEP*4u){return count/4u*4u+row%4u;}
    return u32(x[token+SELECTED+row/4u])*4u+row%4u;
}
