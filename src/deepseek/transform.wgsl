
// RMSNorm. Each BF16 square fits exactly in FP32. Use the same aligned
// integer reduction as QK, including a term for epsilon per channel.
var<workgroup> rms_peak:array<u32,128>;
var<workgroup> rms_digits:array<vec3i,128>;
var<workgroup> rms_inverse:f32;

// Multiply a base-2^15 number by a 25-bit mantissa without overflowing
// any 32-bit partial product. Two multiplies cover a squared midpoint.
fn times25(a:array<u32,9>, m:u32) -> array<u32,9> {
    var result:array<u32,9>;
    var carry=0u;
    for(var j=0u; j<9u; j++) {
        let p=a[j]*(m&32767u)+carry;
        result[j]=p&32767u;
        carry=(p>>15u)+a[j]*(m>>15u);
    }
    return result;
}

// Is sqrt(width/sum) above the midpoint between r and the next float?
// sum = integer * 2^(peak-174), midpoint = m * 2^(exponent(r)-151).
fn above_midpoint(a:array<u32,9>,peak:u32,r:u32)->bool {
    let m=2u*significand(r)+1u;
    let product=times25(times25(a,m),m);
    let shift=476u-peak-2u*exponent(r);
    let start=shift/15u;
    let width=op.x<<(shift%15u);
    for(var j=8i; j>=0; j--){
        var target_digit=0u;
        if (u32(j)==start) { target_digit=width&32767u; }
        if (u32(j)==start+1u) { target_digit=width>>15u; }
        if(product[j]!=target_digit) { return product[j]<target_digit; }
    }
    return (r&1u)!=0u;
}

fn rounded_inverse(sum:vec3i, peak:u32)->f32 {
    let mid=u32(sum.y)+(u32(sum.x)>>16u);
    let hi=u32(sum.z)+(mid>>16u);
    let lo=(mid<<16u)|(u32(sum.x)&65535u);
    let a=array<u32,9>(lo&32767u,(lo>>15u)&32767u,
        ((lo>>30u)|(hi<<2u))&32767u,(hi>>13u)&32767u,hi>>28u,0u,0u,0u,0u);
    let mean=fixed_float(sum,i32(peak)-174)/f32(op.x);
    var r=bitcast<u32>(inverseSqrt(mean));
    // Only the initial estimate uses the adapter's reciprocal square root.
    for(var i=0u;i<8u;i++) {
        if(above_midpoint(a,peak,r)) { r+=1u; }
        else if(!above_midpoint(a,peak,r-1u)) { r-=1u; }
        else { break; }
    }
    return bitcast<f32>(r);
}

// Keep separate FP32 multiplication and addition rounding at BF16 ties.
fn product32(v:f32,c:f32)->f32 {
    let p=v*c;
    return select(abs(p),-abs(p),p<0.);
}

fn coefficient(index:u32)->f32 { return bitcast<f32>(aux[index]); }

// Only normalize_stream uses this integer view of binding 3. A pair of
// BF16 streams can encode a subnormal if the high half is zero. Keep
// these packed words out of floating point operations and conversions.
@group(0) @binding(3) var<storage,read_write> stream_bits:array<u32>;

// op.x is width. Mode 0 normalizes a projected vector, 1 collapses the
// streams first, 2 also expands a residual update, 3 only expands.
// aux = pre[4], post[4], combination[16], sublayer output[width].
// One workgroup spans a token, so mixing and RMSNorm need no other pass.
@compute @workgroup_size(128)
fn normalize_stream(@builtin(local_invocation_index) lane:u32) {
    let width=op.x;
    // The CPU adds 1e-20 in FP64. Store floor(1e-20 * 2^114)
    // as a 48-bit significand, with biased exponent 60.
    var peak=60u;
    for (var i=lane; i<width; i+=128u) {
        var v=x[i];
        if (op.y!=0u) {
            var collapsed=0.;
            var low=0u;
            for(var j=0u;j<4u;j++){
                var stream=x[j*width+i];
                if (op.y>=2u) {
                    var sum=0.;
                    for(var k=0u;k<4u;k++){
                        sum+=product32(x[k*width+i],coefficient(8u+4u*k+j));
                    }
                    stream=bf(sum+product32(coefficient(24u+i),coefficient(4u+j)));
                    let bits=bitcast<u32>(stream);
                    stream_bits[(j+1u)*width+i]=bits;
                    // Retain full vectors for GPU projections and a compact
                    // copy for the ordered CPU sum of squares and trace.
                    if (j%2u==0u) { low=bits>>16u; }
                    else { stream_bits[(5u+j/2u)*width+i]=bits|low; }
                }
                collapsed+=product32(stream,coefficient(j));
            }
            v=bf(collapsed);
        }
        stream_bits[i]=bitcast<u32>(v);
        peak=max(peak,exponent(bitcast<u32>(v*v)));
    }
    if (op.y==3u) { return; }
    storageBarrier();
    rms_peak[lane]=peak;
    workgroupBarrier();
    for(var s=64u;s>0u;s>>=1u){
        if(lane<s){ rms_peak[lane]=max(rms_peak[lane],rms_peak[lane+s]); }
        workgroupBarrier();
    }
    peak=rms_peak[0];
    var digits_sum=vec3i(0);
    for (var i=lane; i<width; i+=128u) {
        let value=bitcast<f32>(stream_bits[i]);
        let square=bitcast<u32>(value*value);
        digits_sum+=aligned(significand(square)<<8u,peak-exponent(square));
    }
    rms_digits[lane]=digits_sum;
    workgroupBarrier();
    for(var s=64u;s>0u;s>>=1u){
        if(lane<s){ rms_digits[lane]+=rms_digits[lane+s]; }
        workgroupBarrier();
    }
    if(lane==0u){
        let delta=peak-60u;
        let low=select(0u,37393u>>(delta&31u),delta<16u);
        let correction=(aligned(3169126500u,delta)+vec3i(i32(low),0,0))*i32(width);
        rms_inverse=rounded_inverse(rms_digits[0]+correction,peak);
    }
    workgroupBarrier();
    for (var i=lane; i<width; i+=128u) {
        let weight=bitcast<f32>((weights[i/2u]<<(16u*(1u-i%2u)))&0xffff0000u);
        let value=bitcast<f32>(stream_bits[i]);
        stream_bits[i]=bitcast<u32>(bf(product32(value,rms_inverse)*weight));
    }
}

// op = [head dimension, enable rotation, enable FP8 rounding, output offset].
// The last 64 channels in each head use adjacent real/imaginary pairs.
@compute @workgroup_size(32)
fn transform_heads(@builtin(global_invocation_id) id:vec3u,
                   @builtin(local_invocation_index) lane:u32) {
    let i=id.x;
    let j=i%op.x;
    var v=x[i];
    if(op.y!=0u && j>=op.x-64u) {
        let pair=(j+64u-op.x)&~1u;
        let s=bitcast<f32>(weights[pair]);
        let c=bitcast<f32>(weights[pair+1u]);
        let other=x[i^1u];
        let a=product32(v,c);
        let b=product32(other,s);
        v=bf(select(a-b,b+a,(i&1u)!=0u));
    }
    if(op.z!=0u) { v=quantize32(v,lane); }
    out[op.w+i]=v;
}
