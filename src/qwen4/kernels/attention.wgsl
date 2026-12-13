// The first 9*8192 state elements are reserved for layer-1 PLE history.
const CONV = 73728u;
const DELTA = 98304u;
const BATCH = 273u;
// One logical-to-physical page table per cursor follows shared scratch.
// A zero offset selects the original, contiguous single-sequence kernels.
const PAGE_MAP = KV_PAGE_MAPu;
// Sequential within each channel. Nine saved values for dilation three.
@compute @workgroup_size(64)
fn ple_conv(@builtin(global_invocation_id) id:vec3u){
    let i=id.x;
    let history=i*9u;
    for(var t=0u;t<segment_len();t++){
        let j=(segment_first()+t)*STRIDE+i;
        var sum=bf(4u*i+3u)*x[j+NORM];
        for(var k=0u;k<3u;k++){sum+=bf(4u*i+k)*state[history+3u*k];}
        for(var k=0u;k<8u;k++){state[history+k]=state[history+k+1u];}
        state[history+8u]=x[j+NORM];
        x[j+STREAM]+=x[j+KEY]+silu(sum);
    }
}

fn segment_first()->u32 {
    if(PAGE_MAP==0u){return 0u;}
    return u32(x[284u+op.w*2u]);
}
fn segment_len()->u32 {
    if(PAGE_MAP==0u){return u32(x[BATCH]);}
    return u32(x[285u+op.w*2u]);
}

@compute @workgroup_size(64)
fn conv(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x;
    let history=CONV+3u*i;
    for(var t=0u;t<segment_len();t++){
        let j=(segment_first()+t)*STRIDE+QKV+i;
        var sum=x[j]*fp(i*4u+3u);
        for(var k=0u;k<3u;k++){sum+=state[history+k]*fp(i*4u+k);}
        state[history]=state[history+1u];
        state[history+1u]=state[history+2u];
        state[history+2u]=x[j];
        x[j]=silu(sum);
    }
}

@compute @workgroup_size(64)
fn l2_norm(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let i=id.y*STRIDE+QKV+id.x*128u+lane;
    let a=x[i];
    let b=x[i+64u];
    let scale=inverseSqrt(reduce(lane,a*a+b*b)+1e-6);
    x[i]=a*scale;
    x[i+64u]=b*scale;
}

@compute @workgroup_size(32)
fn softplus(@builtin(global_invocation_id) id:vec3u){
    let i=id.y*STRIDE+BA+id.x+32u;
    let v=x[i]+fp(id.x);
    x[i]=max(v,0.0)+log(1.0+exp(-abs(v)));
}

// Match the reference shader's FP32 contraction on Radeon. Saving a
// rounded beta*residual changes the update, so the journal keeps them apart.
fn delta_update(value:f32,decay:f32,beta:f32,residual:f32,key:f32)->f32 {
    return fma(beta,residual*key,value*decay);
}

// A workgroup holds 32 independent columns of this head's 128x128 state.
// Each lane is the only reader/writer of its column. Keep that column in
// workgroup memory across the prompt. Save the final state for ordinary
// batches or just the updates for speculative batches.
var<workgroup> local_state: array<f32,4096>;
@compute @workgroup_size(32)
fn delta_net(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_index) lane:u32) {
    run_delta(id,lane,false);
}

@compute @workgroup_size(32)
fn verify_delta(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_index) lane:u32) {
    run_delta(id,lane,true);
}

fn run_delta(id:vec3u,lane:u32,journal:bool) {
    let head=id.x/128u;
    let row=DELTA+head*16384u+id.x%128u;
    for(var j=0u;j<128u;j+=8u){
        local_state[(j+0u)*32u+lane]=state[row+(j+0u)*128u];
        local_state[(j+1u)*32u+lane]=state[row+(j+1u)*128u];
        local_state[(j+2u)*32u+lane]=state[row+(j+2u)*128u];
        local_state[(j+3u)*32u+lane]=state[row+(j+3u)*128u];
        local_state[(j+4u)*32u+lane]=state[row+(j+4u)*128u];
        local_state[(j+5u)*32u+lane]=state[row+(j+5u)*128u];
        local_state[(j+6u)*32u+lane]=state[row+(j+6u)*128u];
        local_state[(j+7u)*32u+lane]=state[row+(j+7u)*128u];
    }
    for(var t=0u;t<segment_len();t++){
        let token=(segment_first()+t)*STRIDE;
        let q=token+QKV+head%16u*128u;
        let k=q+2048u;
        let decay=exp(x[token+BA+32u+head]*fp(head));
        let denominator=1.0+exp(-x[token+BA+head]);
        let beta=1.0/denominator;
        var prediction=0.0;
        for(var j=0u;j<128u;j+=8u){
            prediction+=local_state[(j+0u)*32u+lane]*x[k+(j+0u)];
            prediction+=local_state[(j+1u)*32u+lane]*x[k+(j+1u)];
            prediction+=local_state[(j+2u)*32u+lane]*x[k+(j+2u)];
            prediction+=local_state[(j+3u)*32u+lane]*x[k+(j+3u)];
            prediction+=local_state[(j+4u)*32u+lane]*x[k+(j+4u)];
            prediction+=local_state[(j+5u)*32u+lane]*x[k+(j+5u)];
            prediction+=local_state[(j+6u)*32u+lane]*x[k+(j+6u)];
            prediction+=local_state[(j+7u)*32u+lane]*x[k+(j+7u)];
        }
        let residual=x[token+QKV+4096u+id.x]-decay*prediction;
        // The update is sensitive to floating-point contraction. Keep its
        // original scalar order even when loading predictions eight at a time.
        var result=0.0;
        for(var j=0u;j<128u;j++){
            let i=j*32u+lane;
            let updated=delta_update(local_state[i],decay,beta,residual,x[k+j]);
            local_state[i]=updated;
            result+=updated*x[q+j];
        }
        x[token+ATTN+id.x]=result*inverseSqrt(128.0);
        if(journal){
            record_delta(t,id.x,head,residual,decay,denominator);
        }
    }
    if(journal){return;}
    for(var j=0u;j<128u;j+=8u){
        state[row+(j+0u)*128u]=local_state[(j+0u)*32u+lane];
        state[row+(j+1u)*128u]=local_state[(j+1u)*32u+lane];
        state[row+(j+2u)*128u]=local_state[(j+2u)*32u+lane];
        state[row+(j+3u)*128u]=local_state[(j+3u)*32u+lane];
        state[row+(j+4u)*128u]=local_state[(j+4u)*32u+lane];
        state[row+(j+5u)*128u]=local_state[(j+5u)*32u+lane];
        state[row+(j+6u)*128u]=local_state[(j+6u)*32u+lane];
        state[row+(j+7u)*128u]=local_state[(j+7u)*32u+lane];
    }
}

@compute @workgroup_size(64)
fn delta_gate(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let start=id.y*STRIDE+id.x*128u;
    let a=x[start+ATTN+lane];
    let b=x[start+ATTN+lane+64u];
    let scale=inverseSqrt(reduce(lane,a*a+b*b)/128.0+1e-6);
    for(var i=lane;i<128u;i+=64u){
        x[start+ATTN+i]*=scale*fp(i)*sigmoid(x[start+QKV+8192u+i]);
    }
}

// A KV entry point uses this integer view of binding 2 exclusively. The
// indexer and recurrent kernels use the separate FP32 view. Integer stores
// preserve arbitrary packed halves, even bit patterns that encode FP32 NaNs.
@group(0) @binding(2) var<storage, read_write> kv_words:array<u32>;
// Specialize away the second binding for GPU-only engines.
const KV_HOST_START=KV_SPLIT_WORDSu;
KV_ACCESSORS
const KV_LANES=KV_PACKINGu;
const KV_HALF=KV_LANES==2u;
const KV_INT4=KV_LANES==8u;
const KV_QUANT=KV_LANES>=4u;
// Each quantized row has 64 or 128 packed words plus eight scales per K or V.
// Scales follow data in the same ordering (channel-major K, row-major V).
const KV_DATA=512u/KV_LANES;
const KV_ROW=KV_DATA+select(0u,8u,KV_QUANT);
const KV_PAGE=128u*KV_ROW;

// Some Vulkan drivers lower pack2x16float to a truncating conversion.
// Explicit ties-to-even keeps cache writes consistent with CPU half::f16.
fn kv_half_bits(value:f32)->u32{
    let bits=bitcast<u32>(value);
    let sign=(bits>>16u)&0x8000u;
    let mag=bits&0x7fffffffu;
    if(mag>=0x7f800000u){
        return sign|select(0x7c00u,0x7e00u,mag>0x7f800000u);
    }
    if(mag<0x38800000u){
        // The FP32 spacing at 0.5 equals the FP16 subnormal step.
        return sign|(bitcast<u32>(0.5+abs(value))-0x3f000000u);
    }
    let rounded=mag+0xfffu+((mag>>13u)&1u);
    return sign|min(0x7c00u,(rounded-0x38000000u)>>13u);
}

fn kv_pack(pair:vec2f)->u32{
    return kv_half_bits(pair.x)|(kv_half_bits(pair.y)<<16u);
}

// Each 64-row page stores keys in channel-major order, then values in
// position-major order. Pack channels within a row so one lane always owns
// a full word, including during speculative overwrite and partial prefill.
fn kv_page_base(token:u32,t:u32)->u32 {
    if(PAGE_MAP==0u){
        return (t/64u)*(KV_PAGE+select(0u,64u*160u,KV_HOST_START!=0u));
    }
    let slot=u32(x[token+POSITION+1u]);
    let page=u32(x[PAGE_MAP+slot*(INDEX_ROWS/64u)+t/64u]);
    // Keep raw and pooled index keys beside each page's K/V. Arena
    // growth can copy old pages as opaque bytes without relocating them.
    return page*(KV_PAGE+64u*160u);
}
fn key_offset(token:u32,t:u32,channel:u32)->u32{
    return kv_page_base(token,t) + (channel/KV_LANES)*64u + t%64u;
}
fn value_offset(token:u32,t:u32,channel:u32)->u32{
    return kv_page_base(token,t) + KV_PAGE/2u + (t%64u)*KV_ROW + channel/KV_LANES;
}

// Floating point pages and DFlash rings only.
fn kv_float(word:u32)->vec2f{
    if(KV_LANES!=1u){return unpack2x16float(word);}
    return vec2f(bitcast<f32>(word),0.0);
}
fn kv_read(at:u32)->vec2f{
    return kv_float(kv_load(at));
}

// Text positions share the three M-RoPE coordinates. Only the first 64
// channels of each 256-wide head are rotated. Cache offsets use the same page index.
var<workgroup> rope_keys:array<f32,256>;
var<workgroup> kv_peaks:array<vec2f,64>;

fn abs_peak(v:vec4f)->f32{
    let a=abs(v);
    return max(max(a.x,a.y),max(a.z,a.w));
}
fn kv_pack_int8(v:vec4f,scale:f32)->u32{
    if(scale==0.0){return 0u;}
    return pack4xI8(vec4i(clamp(round(v/scale),vec4f(-127.0),vec4f(127.0))));
}
// A nibble holds a signed two's-complement value. The four low nibbles
// encode the first vec4, the four high nibbles the adjacent vec4.
fn kv_pack_int4(a:vec4f,b:vec4f,scale:f32)->u32{
    return (kv_pack_int8(a,scale)&0x0f0f0f0fu)|((kv_pack_int8(b,scale)&0x0f0f0f0fu)<<4u);
}
fn kv_unquant(word:u32,part:u32)->vec4f{
    if(KV_INT4){
        let codes=((word>>(part*4u))&0x0f0f0f0fu)^0x08080808u;
        return vec4f(unpack4xU8(codes))-vec4f(8.);
    }
    return vec4f(unpack4xI8(word));
}
fn store_quantized(token:u32,pos:u32,head:u32,lane:u32,start:u32){
    let j=lane*4u;
    let key=vec4f(rope_keys[j],rope_keys[j+1u],rope_keys[j+2u],rope_keys[j+3u]);
    let value=activations(start+512u+j);
    // Four independent 16-lane reductions per workgroup. No subgroup
    // size assumptions, and no shared scale between K and V.
    let group_lane=lane%16u;
    kv_peaks[lane]=vec2f(abs_peak(key),abs_peak(value));
    workgroupBarrier();
    for(var n=8u;n>0u;n>>=1u){
        if(group_lane<n){kv_peaks[lane]=max(kv_peaks[lane],kv_peaks[lane+n]);}
        workgroupBarrier();
    }
    let scale=kv_peaks[lane-group_lane]/select(127.0,7.0,KV_INT4);
    let channel=head*256u+j;
    let k=key_offset(token,pos,0u);
    let v=value_offset(token,pos,0u);
    if(group_lane==0u){
        kv_store(k+(KV_DATA+channel/64u)*64u,bitcast<u32>(scale.x));
        kv_store(v+KV_DATA+channel/64u,bitcast<u32>(scale.y));
    }
    if(KV_INT4){
        if(lane%2u==0u){
            let other=vec4f(rope_keys[j+4u],rope_keys[j+5u],rope_keys[j+6u],rope_keys[j+7u]);
            kv_store(k+channel/8u*64u,kv_pack_int4(key,other,scale.x));
            kv_store(v+channel/8u,kv_pack_int4(value,activations(start+516u+j),scale.y));
        }
    }else{
        kv_store(k+channel/4u*64u,kv_pack_int8(key,scale.x));
        kv_store(v+channel/4u,kv_pack_int8(value,scale.y));
    }
}
@compute @workgroup_size(64)
fn rope(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let token=id.y*STRIDE;
    let start=token+op.x+id.x*op.z;
    let pos=u32(x[token+POSITION]);
    var sum=0.0;
    for(var j=lane;j<256u;j+=64u){sum+=x[start+j]*x[start+j];}
    let inv=inverseSqrt(reduce(lane,sum)/256.0+1e-6);
    let angle=f32(pos)*pow(10000000.0,-f32(lane%32u)/32.0);
    let other=lane^32u;
    let pair=x[start+other]*fp(other)*inv;
    let first=x[start+lane]*fp(lane)*inv;
    storageBarrier();
    for(var j=lane;j<256u;j+=64u){
        var v=x[start+j]*fp(j)*inv;
        if(j<64u){v=first*cos(angle)+select(-pair,pair,j>=32u)*sin(angle);}
        if(op.z==256u){
            if(KV_LANES!=1u){
                rope_keys[j]=v;
            }else{
                kv_store(key_offset(token,pos,id.x*256u+j),bitcast<u32>(v));
                kv_store(value_offset(token,pos,id.x*256u+j),bitcast<u32>(x[start+512u+j]));
            }
        }else{
            x[start+j]=v;
        }
    }
    if(KV_QUANT && op.z==256u){
        workgroupBarrier();
        store_quantized(token,pos,id.x,lane,start);
    }else if(KV_HALF && op.z==256u){
        workgroupBarrier();
        for(var j=lane*2u;j<256u;j+=128u){
            let key=vec2f(rope_keys[j],rope_keys[j+1u]);
            let value=vec2f(x[start+512u+j],x[start+513u+j]);
            kv_store(key_offset(token,pos,id.x*256u+j),kv_pack(key));
            kv_store(value_offset(token,pos,id.x*256u+j),kv_pack(value));
        }
    }
}

// Include up to three tail positions beyond the complete pool budget.
const SCORE_STRIDE=2052u;
var<workgroup> scores:array<f32,SCORE_STRIDE>;
var<workgroup> value_rows:array<u32,513>;
var<workgroup> value_sums:array<vec4f,64>;
// Token workspace shared with the later expert stage. At most 16 * 2052
// scores, ending before the job list. The output head has separate scratch.
const SCORES_BASE = 51200u;

// One workgroup per 64 cached keys and query head. Keep each dot product
// in its original order. Threads read contiguous key elements across time.
@compute @workgroup_size(64)
fn attention_scores(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let token=id.y*STRIDE;
    let head=id.x/33u;
    let row=(id.x%33u)*64u+lane;
    let count=u32(x[token+POSITION])+1u;
    if(row>=visible_count(count)){return;}
    let t=visible_row(token,count,row);
    let q=token+QKV+head*512u;
    let kv=(head/8u)*256u;
    var sum=0.0;
    let base=key_offset(token,t,kv);
    if(KV_QUANT){
        let scales=key_offset(token,t,0u)+(KV_DATA+kv/64u)*64u;
        for(var block=0u;block<4u;block++){
            var partial=0.0;
            for(var j=block*64u;j<(block+1u)*64u;j+=16u){
                let at=base+j/KV_LANES*64u;
                if(KV_INT4){
                    let a=kv_load(at);
                    let b=kv_load(at+64u);
                    partial+=dot(kv_unquant(a,0u),activations(q+j));
                    partial+=dot(kv_unquant(a,1u),activations(q+j+4u));
                    partial+=dot(kv_unquant(b,0u),activations(q+j+8u));
                    partial+=dot(kv_unquant(b,1u),activations(q+j+12u));
                }else{
                    partial+=dot(vec4f(unpack4xI8(kv_load(at))),activations(q+j));
                    partial+=dot(vec4f(unpack4xI8(kv_load(at+64u))),activations(q+j+4u));
                    partial+=dot(vec4f(unpack4xI8(kv_load(at+128u))),activations(q+j+8u));
                    partial+=dot(vec4f(unpack4xI8(kv_load(at+192u))),activations(q+j+12u));
                }
            }
            sum+=partial*bitcast<f32>(kv_load(scales+block*64u));
        }
        x[token+SCORES_BASE+head*SCORE_STRIDE+row]=sum/16.0;
        return;
    }
    for(var j=0u;j<256u;j+=8u){
        let at=base+(j/KV_LANES)*64u;
        if(KV_HALF){
            let a=kv_read(at);
            let b=kv_read(at+64u);
            let c=kv_read(at+128u);
            let d=kv_read(at+192u);
            sum+=a.x*x[q+j];
            sum+=a.y*x[q+j+1u];
            sum+=b.x*x[q+j+2u];
            sum+=b.y*x[q+j+3u];
            sum+=c.x*x[q+j+4u];
            sum+=c.y*x[q+j+5u];
            sum+=d.x*x[q+j+6u];
            sum+=d.y*x[q+j+7u];
        }else{
            sum+=kv_read(at).x*x[q+j];
            sum+=kv_read(at+64u).x*x[q+j+1u];
            sum+=kv_read(at+128u).x*x[q+j+2u];
            sum+=kv_read(at+192u).x*x[q+j+3u];
            sum+=kv_read(at+256u).x*x[q+j+4u];
            sum+=kv_read(at+320u).x*x[q+j+5u];
            sum+=kv_read(at+384u).x*x[q+j+6u];
            sum+=kv_read(at+448u).x*x[q+j+7u];
        }
    }
    x[token+SCORES_BASE+head*SCORE_STRIDE+row]=sum/16.0;
}

// Each lane accumulates one packed word in FP32.
@compute @workgroup_size(64)
fn attention_values(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let token=id.y*STRIDE;
    let end=u32(x[token+POSITION])+1u;
    let count=visible_count(end);
    let tiles=select(4u/KV_LANES,4u,KV_QUANT);
    let head=id.x/tiles;
    let q=token+QKV+head*512u;
    let kv=(head/8u)*256u;
    // All four values from a pool occupy the same KV page.
    for(var i=lane;i*4u<count;i+=64u){
        value_rows[i]=value_offset(token,visible_row(token,end,i*4u),kv);
    }
    var peak=-3.4e38;
    for(var t=lane;t<count;t+=64u){
        scores[t]=x[token+SCORES_BASE+head*SCORE_STRIDE+t];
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
        if(KV_QUANT){
            // Fold the V scale into the numerator after counting its
            // unscaled softmax weight in the denominator.
            let offset=KV_DATA-kv/KV_LANES+kv/64u+id.x%4u;
            let at=value_rows[t/4u]+(t%4u)*KV_ROW;
            scores[t]*=bitcast<f32>(kv_load(at+offset));
        }
    }
    let inv=1.0/reduce(lane,total);
    if(KV_QUANT){
        // One 64-channel group per workgroup. Four sets of lanes sum
        // separate positions, processing four independent loads at a time.
        let block=id.x%4u;
        let col=block*16u+lane%16u;
        let row=lane/16u;
        var value=vec4f(0.0);
        let base=row*KV_ROW+select(col,col/2u,KV_INT4);
        let part=col%2u;
        var t=row;
        for(;t+12u<count;t+=16u){
            let g=t/4u;
            value+=scores[t]*kv_unquant(kv_load(value_rows[g]+base),part);
            value+=scores[t+4u]*kv_unquant(kv_load(value_rows[g+1u]+base),part);
            value+=scores[t+8u]*kv_unquant(kv_load(value_rows[g+2u]+base),part);
            value+=scores[t+12u]*kv_unquant(kv_load(value_rows[g+3u]+base),part);
        }
        for(;t<count;t+=4u){
            value+=scores[t]*kv_unquant(kv_load(value_rows[t/4u]+base),part);
        }
        value_sums[lane]=value;
        workgroupBarrier();
        if(row==0u){
            let sum=(value_sums[lane]+value_sums[lane+16u])+
                    (value_sums[lane+32u]+value_sums[lane+48u]);
            let channel=col*4u;
            let out=token+ATTN+head*256u+channel;
            for(var i=0u;i<4u;i++){
                x[out+i]=sum[i]*inv*sigmoid(x[q+256u+channel+i]);
            }
        }
        return;
    }
    let j=(id.x%tiles)*64u+lane;
    var val=vec2f(0.0);
    var p=0u;
    for(;p+3u<count;p+=4u){
        let at=value_rows[p/4u]+j;
        val+=scores[p+0u]*kv_read(at);
        val+=scores[p+1u]*kv_read(at+KV_ROW);
        val+=scores[p+2u]*kv_read(at+2u*KV_ROW);
        val+=scores[p+3u]*kv_read(at+3u*KV_ROW);
    }
    for(;p<count;p++){val+=scores[p]*kv_read(value_rows[p/4u]+j+(p%4u)*KV_ROW);}
    let channel=j*KV_LANES;
    let out=token+ATTN+head*256u+channel;
    x[out]=val.x*inv*sigmoid(x[q+256u+channel]);
    if(KV_HALF){x[out+1u]=val.y*inv*sigmoid(x[q+257u+channel]);}
}
