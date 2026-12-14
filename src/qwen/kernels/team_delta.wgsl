// Process a 128-element FP32 DeltaNet column with eight lanes. Each lane
// owns four vectors, spaced 32 channels apart. A 64-lane group therefore
// updates eight columns, independent of a subgroup width of 32 or 64.
struct Stripe {
    a:vec4f, b:vec4f, c:vec4f, d:vec4f,
}

struct DeltaInput {
    q:Stripe, k:Stripe, value:f32, decay:f32, beta:f32,
}

fn delta_stripe(i:u32)->Stripe {
    return Stripe(activations(i),activations(i+32u),activations(i+64u),activations(i+96u));
}

fn delta_input(token:u32,channel:u32,key:u32,head:u32,rate:f32)->DeltaInput {
    let addr=token*STRIDE;
    let q=addr+QKV+key;
    return DeltaInput(delta_stripe(q),delta_stripe(q+2048u),x[addr+QKV+4096u+channel],
        exp(x[addr+BA+32u+head]*rate),sigmoid(x[addr+BA+head]));
}

// All lanes receive the same sum. This changes the FP32 reduction order
// relative to the serial column kernel but preserves token order.
fn stripe_sum(s:Stripe,v:Stripe)->f32 {
    var r=dot(s.a,v.a)+dot(s.b,v.b)+dot(s.c,v.c)+dot(s.d,v.d);
    r+=subgroupShuffleXor(r,4u);
    r+=subgroupShuffleXor(r,2u);
    r+=subgroupShuffleXor(r,1u);
    return r;
}

fn advance_column(s:Stripe,v:DeltaInput,output:u32,lane:u32)->Stripe {
    let pred=stripe_sum(s,v.k);
    let residual=v.value-clamp(v.decay*pred,-3.402823466e38,3.402823466e38);
    let beta=vec4f(v.beta);
    let next=Stripe(
        fma(beta,residual*v.k.a,s.a*v.decay),
        fma(beta,residual*v.k.b,s.b*v.decay),
        fma(beta,residual*v.k.c,s.c*v.decay),
        fma(beta,residual*v.k.d,s.d*v.decay));
    let sum=stripe_sum(next,v.q);
    if(lane==0u){x[output]=sum*inverseSqrt(128.0);}
    return next;
}

fn read_four(i:u32)->vec4f {
    return vec4f(state[i],state[i+128u],state[i+256u],state[i+384u]);
}

fn write_four(i:u32,v:vec4f) {
    state[i]=v.x;
    state[i+128u]=v.y;
    state[i+256u]=v.z;
    state[i+384u]=v.w;
}

@compute @workgroup_size(64)
fn stripe_delta(@builtin(workgroup_id) group:vec3u,
    @builtin(subgroup_id) sg:u32,@builtin(subgroup_invocation_id) local:u32) {
    let lane=local%8u;
    let col=group.x*8u+sg*4u+local/8u;
    let head=col/128u;
    let row=DELTA+head*16384u+col%128u+lane*512u;
    let first=segment_first();
    let key=head%16u*128u+lane*4u;
    var s=Stripe(read_four(row),read_four(row+4096u),read_four(row+8192u),read_four(row+12288u));
    if(sg==0u && local==0u){prompt_rows=segment_len();}
    let n=workgroupUniformLoad(&prompt_rows);
    let rate=fp(head);
    for(var t=0u;t<n;t+=2u){
        // Issue both rows' reads before the dependent state updates. On
        // an odd tail, read the last valid row twice but advance only once.
        let a=delta_input(first+t,col,key,head,rate);
        let b=delta_input(first+min(t+1u,n-1u),col,key,head,rate);
        let dst=(first+t)*STRIDE+ATTN+col;
        s=advance_column(s,a,dst,lane);
        if(t+1u<n){s=advance_column(s,b,dst+STRIDE,lane);}
    }
    write_four(row,s.a);
    write_four(row+4096u,s.b);
    write_four(row+8192u,s.c);
    write_four(row+12288u,s.d);
}
