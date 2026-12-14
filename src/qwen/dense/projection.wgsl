// op = [input, output, blocks of 256 per row, add residual]. The
// pipeline constant selects the packed format once for each matrix.
override kind: u32 = 0u;

fn unpack_q6(at:u32,c:u32)->vec4f {
    let stripe=c/128u;
    let l=q3_word(at+stripe*64u+c%64u);
    let h=q3_word(at+128u+stripe*32u+c%32u);
    let low=(l>>(4u*(c/64u%2u)))&0x0f0f0f0fu;
    let high=(h>>(2u*(c/32u%4u)))&0x03030303u;
    let scale=bitcast<i32>(get_byte(at+192u+c/16u)<<24u)>>24u;
    let d=unpack2x16float(weights[(at+208u)/4u])[at%4u/2u];
    return (vec4f(unpack4xU8(low|(high<<4u)))-vec4f(32.))*(d*f32(scale));
}

fn decode4(b:u32,c:u32)->vec4f {
    if(kind==11u){return unpack_q3(b*110u,c);}
    if(kind==12u){return unpack_k45(b*36u,c,false);}
    if(kind==13u){return unpack_k45(b*44u,c,true);}
    if(kind==14u){return unpack_q6(b*210u,c);}
    let off=b*256u+c;
    return vec4f(fp(off),fp(off+1u),fp(off+2u),fp(off+3u));
}

@compute @workgroup_size(64)
fn project(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let c=lane*4u;
    var acc=0.;
    for(var b=0u;b<op.z;b++){
        let value=activations(op.x+256u*b+c);
        acc+=dot(value,decode4(id.x*op.z+b,c));
    }
    let value=reduce(lane,acc);
    if(lane==0u){
        let dst=op.y+id.x;
        if(op.w!=0u){x[dst]+=value;}else{x[dst]=value;}
    }
}

@compute @workgroup_size(64)
fn rms(@builtin(local_invocation_index) lane:u32){
    var norm=0.;
    for(var i=lane;i<WIDTH;i+=64u){
        let a=x[STREAM+i];
        norm+=a*a;
    }
    let inv=inverseSqrt(reduce(lane,norm)/f32(WIDTH)+1e-6);
    for(var i=lane;i<WIDTH;i+=64u){
        x[NORM+i]=x[STREAM+i]*inv*fp(i);
    }
}

@compute @workgroup_size(64)
fn swiglu(@builtin(global_invocation_id) id:vec3u){
    x[GATE+id.x]=silu(x[GATE+id.x])*x[UP+id.x];
}
