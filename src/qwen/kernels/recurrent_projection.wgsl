// Dense projections do not touch recurrent state. Bind the packed BF16
// coefficient matrix and its FP32 bias at the state binding for this pass.
@group(0) @binding(2) var<storage,read_write> coefficients:array<u32>;

fn coefficient4(i:u32)->vec4f {
    let a=coefficients[i];
    let b=coefficients[i+1u];
    return bitcast<vec4f>(vec4u(a<<16u,a&0xffff0000u,b<<16u,b&0xffff0000u));
}
fn rate_add(value:f32,col:u32)->f32 {
    if(col<32u){return value;}
    let v=value+bitcast<f32>(coefficients[65536u+col-32u]);
    return max(v,0.)+log(1.+exp(-abs(v)));
}

// Each 32-lane team handles one coefficient. Keep the 64 original
// partials independent up to the first step of the reduction tree.
fn recurrent_rates(id:vec3u,sg:u32,local:u32,rows:u32) {
    let lane=local%32u;
    let col=(id.x-6144u)*2u+sg+local/32u;
    let first=id.y*8u;
    var lo=vec4f(0.);
    var hi=vec4f(0.);
    var lo2=vec4f(0.);
    var hi2=vec4f(0.);
    for(var k=0u;k<8u;k++){
        let j=k*256u+lane*4u;
        let p=col*1024u+j/2u;
        let a=coefficient4(p);
        let b=coefficient4(p+64u);
        let i=first*STRIDE+MIX+j;
        lo+=window_product(a,i,rows);
        hi+=window_product(b,i+128u,rows);
        if(rows==8u){
            lo2+=window_product(a,i+4u*STRIDE,4u);
            hi2+=window_product(b,i+128u+4u*STRIDE,4u);
        }
    }
    let v=stripe_fold(lo,hi);
    var upper=vec4f(0.);
    if(rows==8u){upper=stripe_fold(lo2,hi2);}
    if(lane==0u){
        let count=min(rows,u32(x[273u])-first);
        for(var t=0u;t<count;t++){
            let r=select(v[t%4u],upper[t%4u],t>=4u);
            x[(first+t)*STRIDE+BA+col]=rate_add(r,col);
        }
    }
}
@compute @workgroup_size(64)
fn stripe_recurrent_1(@builtin(workgroup_id) id:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32){
    if(id.x<6144u){
        stripe_dot(id.x*2u+sg+local/32u,local%32u,2048u);
    }else{
        recurrent_rates(id,sg,local,1u);
    }
}
@compute @workgroup_size(64)
fn stripe_recurrent_4(@builtin(workgroup_id) id:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32){
    if(id.x<6144u){
        stripe_window(id,sg,local,2048u,4u);
    }else{
        recurrent_rates(id,sg,local,4u);
    }
}
@compute @workgroup_size(64)
fn stripe_recurrent_8(@builtin(workgroup_id) id:vec3u,
    @builtin(subgroup_id) sg:u32, @builtin(subgroup_invocation_id) local:u32){
    if(id.x<6144u){
        packed_pair(id.x*2u,sg*32u+local,2048u,true,id.y*8u);
    }else{
        recurrent_rates(id,sg,local,8u);
    }
}
