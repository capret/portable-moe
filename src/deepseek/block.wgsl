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

// Round the numerators to BF16 for the value product. The attention
// sink contributes to normalization only. One group owns a query head.
var<workgroup> probs:array<f32,128>;
@compute @workgroup_size(128)
fn window(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let base=group.x*512u;
    var score=-3.4e38;
    if(lane<op.x){
        var sum=0.;
        for(var i=0u;i<512u;i++){
            sum+=x[base+i]*bitcast<f32>(weights[lane*512u+i]);
        }
        score=sum*inverseSqrt(512.);
    }
    partial[lane]=score;
    workgroupBarrier();
    for(var i=64u;i>0u;i>>=1u){
        if(lane<i){partial[lane]=max(partial[lane],partial[lane+i]);}
        workgroupBarrier();
    }
    let peak=partial[0];
    workgroupBarrier();
    let w=select(0.,exp(score-peak),lane<op.x);
    probs[lane]=bf(w);
    partial[lane]=w;
    workgroupBarrier();
    for(var i=64u;i>0u;i>>=1u){
        if(lane<i){partial[lane]+=partial[lane+i];}
        workgroupBarrier();
    }
    let denom=partial[0]+exp(bitcast<f32>(aux[group.x])-peak);
    for(var d=lane;d<512u;d+=128u){
        var value=0.;
        for(var t=0u;t<op.x;t++){
            value+=probs[t]*bitcast<f32>(weights[t*512u+d]);
        }
        out[base+d]=bf(value/denom);
    }
}

// Text routing. Bias affects the ranking only. Re-normalize the six
// original sqrt(softplus) scores after selection, with a route scale of 1.5.
var<workgroup> raw:array<f32,384>;
var<workgroup> rank:array<f32,384>;
var<workgroup> best:array<u32,128>;
var<workgroup> picked:array<u32,6>;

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
        raw[i]=s;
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
            picked[k]=best[0];
            rank[best[0]]=-3.4e38;
        }
        workgroupBarrier();
    }
    if(lane<6u){
        var sum=0.;
        for(var j=0u;j<6u;j++){sum+=raw[picked[j]];}
        out[lane]=f32(picked[lane]);
        out[lane+6u]=1.5*raw[picked[lane]]/(sum+1e-20);
    }
}
