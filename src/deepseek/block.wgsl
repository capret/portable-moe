// The source checkpoint stores E4M3 values with one E8M0 scale per
// 32x32 tile, and E2M1 expert pairs with one scale per 32 weights.
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> weights:array<u32>;
@group(0) @binding(2) var<storage,read> aux:array<u32>;
@group(0) @binding(3) var<storage,read_write> out:array<f32>;
@group(0) @binding(4) var<uniform> op:vec4u;

fn bf(v:f32)->f32 {
    let bits=bitcast<u32>(v);
    return bitcast<f32>((bits+0x7fffu+((bits>>16u)&1u))&0xffff0000u);
}

fn scale(i:u32)->f32 {
    let code=(aux[i/4u]>>(8u*(i%4u)))&255u;
    return bitcast<f32>(select(code<<23u,0x00400000u,code==0u));
}

fn fp8(v:u32)->f32 {
    let e=(v>>3u)&15u;
    let m=v&7u;
    let f=select(bitcast<f32>(((e+120u)<<23u)|(m<<20u)), f32(m)/512., e==0u);
    return select(f,-f,(v&128u)!=0u);
}

const MAG=array<f32,8>(0.,0.5,1.,1.5,2.,3.,4.,6.);
fn fp4(v:u32)->f32 {
    let f=MAG[v&7u];
    return select(f,-f,(v&8u)!=0u);
}

// op = [row width, rows per independent input group, format, unused].
// Grouped output projections have a different input slice per head group.
fn weight4(row:u32,k:u32)->vec4f {
    let off=row*op.x+k;
    if(op.z==4u){
        let word=weights[off/8u]>>((off%8u)*4u);
        return vec4f(fp4(word),fp4(word>>4u),fp4(word>>8u),fp4(word>>12u))*scale(off/32u);
    }
    if(op.z==8u){
        let b=unpack4xU8(weights[off/4u]);
        return vec4f(fp8(b.x),fp8(b.y),fp8(b.z),fp8(b.w))*scale((row/32u)*(op.x/32u)+k/32u);
    }
    if(op.z==16u){
        let lo=weights[off/2u];
        let hi=weights[off/2u+1u];
        return bitcast<vec4f>(vec4u(lo<<16u,lo&0xffff0000u,hi<<16u,hi&0xffff0000u));
    }
    return vec4f(bitcast<f32>(weights[off]),bitcast<f32>(weights[off+1u]),
                 bitcast<f32>(weights[off+2u]),bitcast<f32>(weights[off+3u]));
}

var<workgroup> partial:array<f32,128>;
@compute @workgroup_size(64)
fn project(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let src=(group.x/op.y)*op.x;
    var sum=0.;
    for(var k=lane*4u;k<op.x;k+=256u){
        let i=src+k;
        sum+=dot(weight4(group.x,k),vec4f(x[i],x[i+1u],x[i+2u],x[i+3u]));
    }
    partial[lane]=sum;
    workgroupBarrier();
    for(var i=32u;i>0u;i>>=1u){
        if(lane<i){partial[lane]+=partial[lane+i];}
        workgroupBarrier();
    }
    if(lane==0u){out[group.x]=partial[0];}
}

// Each position has one key, shared by 32 query heads. The tail of
// the input holds the learned per-head weights including 1/sqrt(32*128).
@compute @workgroup_size(32)
fn score_index(@builtin(workgroup_id) group:vec3u, @builtin(local_invocation_index) head:u32) {
    var sum = 0.;
    for (var d=0u; d<128u; d++) {
        sum += x[head*128u+d] * bitcast<f32>(weights[group.x*128u+d]);
    }
    partial[head] = bf(max(0.,bf(sum))*x[4096u+head]);
    workgroupBarrier();
    for (var i=16u; i>0u; i>>=1u) {
        if (head<i) { partial[head] += partial[head+i]; }
        workgroupBarrier();
    }
    if (head==0u) { out[group.x] = bf(partial[0]); }
}

// Same buffer as compression.rs. Local rows are followed by a list
// of selected indices, then 72 words per packed latent. Each 16-value
// block has an E4M3 scale. The last eight words store all 32 scales.
const INDEX_BASE = 128u * 512u;
const PACKED_BASE = INDEX_BASE + 512u;
fn kv(row:u32, d:u32) -> f32 {
    if (row < op.x) { return bitcast<f32>(weights[row*512u+d]); }
    let id = weights[INDEX_BASE + (row-op.x)];
    let start = PACKED_BASE + id*72u;
    let bits = weights[start + d/8u] >> (4u*(d%8u));
    let block = d/16u;
    let e = weights[start+64u+block/4u] >> (8u*(block%4u));
    return fp4(bits) * fp8(e & 255u);
}

// Online softmax over 64-row tiles. Keep the running denominator in
// FP32, rounding only the value-product numerators to BF16. The sink
// joins the denominator once, after all local and compressed rows.
var<workgroup> probs:array<f32,64>;
@compute @workgroup_size(128)
fn window(@builtin(workgroup_id) group:vec3u, @builtin(local_invocation_index) lane:u32) {
    let base = group.x*512u;
    let count = op.x + op.y;
    var peak = -1.e30;
    var denom = 0.;
    var values = vec4f(0.);
    for (var tile=0u; tile<count; tile+=64u) {
        let n = min(count-tile,64u);
        var score = -1.e30;
        if (lane<n) {
            var dot_qk = 0.;
            for (var i=0u; i<512u; i++) {
                dot_qk += x[base+i] * kv(tile+lane,i);
            }
            score = dot_qk * inverseSqrt(512.);
        }
        partial[lane] = score;
        workgroupBarrier();
        for (var i=32u; i>0u; i>>=1u) {
            if (lane<i) { partial[lane]=max(partial[lane],partial[lane+i]); }
            workgroupBarrier();
        }
        let next = max(peak,partial[0]);
        let rescale = exp(peak-next);
        peak = next;
        workgroupBarrier();
        let w = select(0.,exp(score-peak),lane<n);
        if (lane<64u) { probs[lane]=bf(w); }
        partial[lane] = w;
        workgroupBarrier();
        for (var i=32u; i>0u; i>>=1u) {
            if (lane<i) { partial[lane]+=partial[lane+i]; }
            workgroupBarrier();
        }
        denom = denom * rescale + partial[0];
        values *= rescale;
        for (var k=0u; k<4u; k++) {
            let d = lane + k*128u;
            for (var j=0u; j<n; j++) {
                values[k] += probs[j] * kv(tile+j,d);
            }
        }
        workgroupBarrier();
    }
    denom += exp(bitcast<f32>(aux[group.x])-peak);
    for (var k=0u; k<4u; k++) {
        out[base+lane+k*128u] = bf(values[k]/denom);
    }
}

// Text routing. Bias affects the ranking only. The host normalizes
// the original selected logits with a single rounding to FP32.
var<workgroup> rank:array<f32,384>;
var<workgroup> best:array<u32,128>;

fn winner(a:u32,b:u32)->u32 {
    return select(a,b,rank[b]>rank[a] || (rank[b]==rank[a] && b<a));
}

@compute @workgroup_size(128)
fn route(@builtin(local_invocation_index) lane:u32){
    for(var i=lane;i<384u;i+=128u){
        let v=x[i];
        // log(1+exp(v)) loses precision for strongly negative inputs.
        let a=exp(-abs(v));
        let soft=max(v,0.)+select(log(1.+a),a*(1.-0.5*a),a<0.001);
        let s=sqrt(soft);
        rank[i]=s+bitcast<f32>(weights[i]);
    }
    workgroupBarrier();
    for(var k=0u;k<6u;k++){
        best[lane]=winner(lane,winner(lane+128u,lane+256u));
        workgroupBarrier();
        for(var i=64u;i>0u;i>>=1u){
            if(lane<i){best[lane]=winner(best[lane],best[lane+i]);}
            workgroupBarrier();
        }
        if(lane==0u){
            out[k]=f32(best[0]);
            rank[best[0]]=-3.4e38;
        }
        workgroupBarrier();
    }
}
