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

// op = [row width, rows per independent input group, format, return wide digits].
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

// A BF16 activation (8 significant bits) times a decoded weight
// (at most 24 bits) has an exact u32 mantissa product. Align to the
// largest exponent in the row, then sum three signed base-65536 digits.
// At most 20480 terms contribute to any digit, so i32 cannot overflow.
// Integer reductions avoid floating point reassociation across backends.
var<workgroup> powers:array<u32,64>;
var<workgroup> digits:array<vec3i,64>;

fn exponent(bits:u32) -> u32 {
    return max(1u, (bits >> 23u) & 255u);
}

fn significand(bits:u32) -> u32 {
    return (bits & 0x7fffffu) | select(0u, 0x800000u, (bits & 0x7f800000u) != 0u);
}

fn aligned(m:u32, delta:u32) -> vec3i {
    // Shifts in WGSL wrap at 32, so explicitly mask out empty digits.
    let lo = select(m >> ((delta-16u)&31u), m << ((16u-delta)&31u), delta<16u);
    let mid = m >> (delta&31u);
    let hi = m >> ((16u+delta)&31u);
    return vec3i(vec3u(select(0u, lo & 65535u, delta<48u),
                       select(0u, mid & 65535u, delta<32u),
                       select(0u, hi, delta<16u)));
}

// Convert the three signed digits to a single FP32 result. Carry before
// taking the magnitude so cancellation happens entirely in integer space.
// Retain a sticky bit for the final round when the magnitude exceeds u32.
fn fixed_float(sum:vec3i, power:i32) -> f32 {
    var mid = sum.y + (sum.x >> 16u);
    var hi = sum.z + (mid >> 16u);
    let neg = hi < 0;
    let mag = select(sum, -sum, neg);
    mid = mag.y + (mag.x >> 16u);
    hi = mag.z + (mid >> 16u);
    let lo = (u32(mid) << 16u) | (u32(mag.x) & 65535u);
    if (hi == 0 && lo == 0u) { return 0.; }
    var bits = lo;
    var shift = 0u;
    if (hi != 0) {
        shift = 32u - countLeadingZeros(u32(hi));
        bits = (u32(hi) << (32u-shift)) | (lo >> shift);
        if ((lo & ((1u<<shift)-1u)) != 0u) { bits |= 1u; }
    }
    // Make the conversion exact even on targets that truncate u32 to
    // f32. Round to nearest, breaking a halfway tie toward an even LSB.
    if (bits > 0xffffffu) {
        let removed_bits = 8u - countLeadingZeros(bits);
        let halfway = 1u << (removed_bits - 1u);
        let tail = bits & ((1u << removed_bits) - 1u);
        bits >>= removed_bits;
        if (tail > halfway || (tail == halfway && (bits & 1u) != 0u)) {
            bits += 1u;
        }
        shift += removed_bits;
    }
    let value = ldexp(f32(bits), power + i32(shift));
    return select(value, -value, neg);
}

@compute @workgroup_size(64)
fn project_fixed(@builtin(workgroup_id) group:vec3u, @builtin(local_invocation_index) lane:u32) {
    let src = (group.x/op.y)*op.x;
    var peak = 0u;
    for (var k=4u*lane; k<op.x; k+=256u) {
        let w = bitcast<vec4u>(weight4(group.x,k));
        for (var j=0u; j<4u; j++) {
            let a = bitcast<u32>(x[src+k+j]);
            if (significand(a)!=0u && significand(w[j])!=0u) {
                peak = max(peak, exponent(a)+exponent(w[j]));
            }
        }
    }
    powers[lane] = peak;
    workgroupBarrier();
    for (var s=32u; s>0u; s>>=1u) {
        if (lane<s) { powers[lane]=max(powers[lane],powers[lane+s]); }
        workgroupBarrier();
    }
    peak = powers[0];
    var sum = vec3i(0);
    for (var k=4u*lane; k<op.x; k+=256u) {
        let w = bitcast<vec4u>(weight4(group.x,k));
        for (var j=0u; j<4u; j++) {
            let a = bitcast<u32>(x[src+k+j]);
            let m = (significand(a)>>16u) * significand(w[j]);
            let d = aligned(m, peak - exponent(a) - exponent(w[j]));
            sum += select(d, -d, ((a^w[j])>>31u)!=0u);
        }
    }
    digits[lane]=sum;
    workgroupBarrier();
    for (var s=32u; s>0u; s>>=1u) {
        if (lane<s) { digits[lane]+=digits[lane+s]; }
        workgroupBarrier();
    }
    if (lane==0u) {
        if (op.w == 0u) {
            out[group.x] = fixed_float(digits[0], i32(peak) - 300);
            return;
        }
        // Carry in signed arithmetic. Each output digit fits exactly in f32.
        let a = digits[0];
        let mid = a.y + (a.x >> 16u);
        let hi = a.z + (mid >> 16u);
        let i = 5u*group.x;
        out[i] = f32(hi >> 16u);
        out[i+1u] = f32(hi & 65535);
        out[i+2u] = f32(mid & 65535);
        out[i+3u] = f32(a.x & 65535);
        out[i+4u] = f32(peak);
    }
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

// weights holds the current layer's local ring and 64 sinks.
// aux is shared across layers. Each packed row has 64 E2M1 words
// and eight E4M3 scale words. op.z selects this token's index list.
const SINK_BASE = 128u * 512u;
// Four adjacent values come from one FP4 word and one E4M3 scale.
fn kv4(row:u32, d:u32) -> vec4f {
    if (row < op.x) {
        let i = row*512u+d;
        return bitcast<vec4f>(vec4u(weights[i],weights[i+1u],weights[i+2u],weights[i+3u]));
    }
    let id = aux[op.z + (row-op.x)];
    let start = id*72u;
    let bits = aux[start + d/8u] >> (4u*(d%8u));
    let block = d/16u;
    let e = aux[start+64u+block/4u] >> (8u*(block%4u));
    return vec4f(fp4(bits),fp4(bits>>4u),fp4(bits>>8u),fp4(bits>>12u)) * fp8(e & 255u);
}

fn query4(i:u32) -> vec4f {
    return vec4f(x[i],x[i+1u],x[i+2u],x[i+3u]);
}

// A BF16 query times a quantized value fits in FP32. Align the
// 512 products before summation, including the packed shared rows.
fn score_qk(base:u32, row:u32) -> f32 {
    var peak = 0u;
    for (var i=0u; i<512u; i+=4u) {
        let bits = bitcast<vec4u>(query4(base+i)*kv4(row,i));
        for (var j=0u; j<4u; j++) {
            peak = max(peak, exponent(bits[j]));
        }
    }
    var sum = vec3i(0);
    for (var i=0u; i<512u; i+=4u) {
        let bits = bitcast<vec4u>(query4(base+i)*kv4(row,i));
        for (var j=0u; j<4u; j++) {
            let d = aligned(significand(bits[j])<<8u, peak-exponent(bits[j]));
            sum += select(d,-d,(bits[j]>>31u)!=0u);
        }
    }
    // FP32 bias and fraction, plus eight shift and 16 alignment bits.
    return fixed_float(sum, i32(peak) - 174);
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
            score = score_qk(base, tile+lane) * 0.04419417382415922; // 1/sqrt(512)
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
        for (var j=0u; j<n; j++) {
            values += probs[j] * kv4(tile+j,lane*4u);
        }
        workgroupBarrier();
    }
    denom += exp(bitcast<f32>(weights[SINK_BASE+group.x])-peak);
    for (var k=0u; k<4u; k++) {
        out[base+lane*4u+k] = bf(values[k]/denom);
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
        // Evaluate log1p(a) without cancellation near zero using the
        // first three terms of 2*atanh(a/(2+a)), with t < 1/17.
        let a = exp(-abs(v));
        let t = a/(2.+a);
        let small = 2.*t*(1.+t*t*(1./3.+t*t/5.));
        let soft = max(v,0.) + select(log(1.+a), small, a<0.125);
        let s = sqrt(soft);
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
