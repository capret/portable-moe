// Only this entry point uses the integer view. Keep raw GGUF words intact,
// including bit patterns that would become NaN in a floating point load.
@group(0) @binding(1) var<storage, read_write> prompt_bits: array<u32>;
const PLE_LEVELS = array<f32,16>(-127.,-104.,-83.,-65.,-49.,-35.,-22.,-10.,
                                  1.,13.,25.,38.,53.,69.,89.,113.);

// Q8_0 and IQ4_NL both start with one half followed by packed bytes.
// Offsets are in halfwords, so alternate blocks straddle a u32 boundary.
fn input_scale(base:u32)->f32 {
    return unpack2x16float(prompt_bits[base/2u])[base&1u];
}
fn input_payload(base:u32)->u32 {
    let word = prompt_bits[base/2u];
    if ((base&1u)==0u) {return word;}
    return (word>>16u) | (prompt_bits[base/2u+1u]<<16u);
}

fn unpack_token(src:u32,i:u32)->vec4u {
    let token=2u*(src+4u)+17u*(i/8u);
    let q=input_payload(token+1u+2u*(i%8u));
    return bitcast<vec4u>(vec4f(unpack4xI8(q))*input_scale(token));
}

@compute @workgroup_size(64)
fn expand_prompt(@builtin(global_invocation_id) id:vec3u) {
    let row = id.y*STRIDE;
    let src = op.x + id.y*op.y;
    let i = id.x;
    if(i<4u){prompt_bits[row+POSITION+i] = prompt_bits[src+i];}
    let vals = unpack_token(src,i);
    if(op.z==0u){
        for(var j=0u;j<4u;j++){prompt_bits[row+STREAM+i*4u+j]=vals[j];}
        return;
    }
    for(var stream=0u;stream<4u;stream++){
        let out = row+STREAM+stream*2048u+i*4u;
        for(var j=0u;j<4u;j++){prompt_bits[out+j]=vals[j];}
    }
    let block = 2u*(src+4u+544u)+9u*(i/8u);
    let pairs = input_payload(block+1u+2u*(i%4u)) >> ((i%8u)/4u*4u);
    let scale = input_scale(block);
    for(var j=0u;j<4u;j++){
        let level = PLE_LEVELS[(pairs>>(j*8u)) & 15u];
        prompt_bits[row+PLE+i*4u+j]=bitcast<u32>(scale*level);
    }
}

// A DFlash block contains the current token followed by seven masks.
// The mask is read from a single immutable binding for every request.
@compute @workgroup_size(64)
fn expand_draft(@builtin(global_invocation_id) id:vec3u) {
    let t=id.y%8u;
    let src=LOGITS+(id.y/8u)*op.x;
    let row=id.y*STRIDE;
    if(id.x==0u){
        prompt_bits[row+POSITION]=bitcast<u32>(bitcast<f32>(prompt_bits[src])+f32(t));
        prompt_bits[row+POSITION+1u]=prompt_bits[src+1u];
        prompt_bits[row+POSITION+2u]=prompt_bits[src+2u];
    }
    let out=row+STREAM+id.x*4u;
    if(t==0u){
        let values=unpack_token(src,id.x);
        for(var j=0u;j<4u;j++){prompt_bits[out+j]=values[j];}
    }else{
        for(var j=0u;j<4u;j++){prompt_bits[out+j]=weights[id.x*4u+j];}
    }
}
