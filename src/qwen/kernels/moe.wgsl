// The resident slot holds Q2_K gate and up followed by packed down weights.
// All offsets in weights are in u32 words. One workgroup covers one row.
const GATE_WORDS = 86016u;
const SLOT_WORDS = 319488u;

// The output head is idle during routing. Keep its first vocabulary row
// separate from the indirect prompt planner's live feedback above it.
@compute @workgroup_size(256)
fn gather_scores(@builtin(global_invocation_id) id:vec3u) {
    x[LOGITS+id.y*256u+id.x]=x[id.y*STRIDE+id.x];
}

fn unpack_q2(block:u32,c:u32)->vec4f {
    return q2_components(weights[block+20u], get_byte(block*4u+c/16u),
                         weights[block+4u+c/128u*8u+c%32u/4u], c);
}

fn q2_components(scales:u32,scale:u32,qs:u32,c:u32)->vec4f {
    let factors=unpack2x16float(scales);
    let shift=c%128u/32u*2u;
    let codes=unpack4xU8((qs>>shift)&0x03030303u);
    return vec4f(codes)*(factors.x*f32(scale&15u))-vec4f(factors.y*f32(scale>>4u));
}

fn dot_q2(block:u32,c:u32,packed_input:vec4f)->f32 {
    return dot(unpack_q2(block,c),packed_input);
}

// Decode the two compressed projections together and apply SwiGLU before
// writing to memory. No dequantized expert matrix is materialized.
fn gate_up_partial(id:vec3u,lane:u32)->vec2f{
    let task=JOBS+id.y*3u;
    let assignment=u32(x[task]);
    let token=assignment/8u*STRIDE;
    let slot=u32(x[task+1u]);
    let row=slot*SLOT_WORDS+id.x*168u;
    var gate=0.0;
    var up=0.0;
    for(var k=0u;k<8u;k++){
        let first=token+MIX+256u*k+4u*lane;
        let input=vec4f(x[first],x[first+1u],x[first+2u],x[first+3u]);
        gate+=dot_q2(row+21u*k,lane*4u,input);
        up+=dot_q2(row+GATE_WORDS+21u*k,lane*4u,input);
    }
    return vec2f(gate,up);
}

fn write_gate_up(col:u32, task:u32, pair:vec2f){
    let assignment=u32(x[task]);
    x[assignment/8u*STRIDE+HIDDEN+assignment%8u*512u+col]=silu(pair.x)*pair.y;
}

fn store_gate_up(id:vec3u, pair:vec2f){
    write_gate_up(id.x,JOBS+id.y*3u,pair);
}

@compute @workgroup_size(64)
fn expert_gate_up(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let pair=gate_up_partial(id,lane);
    let g=reduce(lane,pair.x);
    let u=reduce(lane,pair.y);
    if(lane==0u){store_gate_up(id,vec2f(g,u));}
}

// Q3_K blocks are 110 bytes, so alternate blocks start half a word in.
fn q3_word(at:u32)->u32 {
    let word=weights[at/4u];
    if(at%4u==0u){return word;}
    return (word>>16u)|(weights[at/4u+1u]<<16u);
}
fn unpack_q3(at:u32,c:u32)->vec4f {
    let g=c/16u;
    let lo=(get_byte(at+96u+g%8u)>>(4u*(g/8u)))&15u;
    let hi=(get_byte(at+104u+g%4u)>>(2u*(g/4u)))&3u;
    let d=unpack2x16float(weights[(at+108u)/4u])[at%4u/2u];
    let scale=d*(f32(lo|(hi<<4u))-32.0);
    let q=q3_word(at+32u+c/128u*32u+c%32u);
    let low=unpack4xU8((q>>(2u*(c/32u%4u)))&0x03030303u);
    let signs=(q3_word(at+c%32u)>>(c/32u))&0x01010101u;
    let bias=unpack4xU8((signs^0x01010101u)<<2u);
    return (vec4f(low)-vec4f(bias))*scale;
}

// All kernels address logical 256-value blocks at the Q4_K slot stride.
// Only the mixed model needs the per-slot format lookup.
fn unpack_down(block:u32,c:u32)->vec4f{
    if(MIXED_DOWN){
        let slot=block/SLOT_WORDS*SLOT_WORDS;
        let base=slot+2u*GATE_WORDS;
        let index=(block-base)/36u;
        if(weights[slot+SLOT_WORDS-1u]==84u){
            return unpack_q2(base+index*21u,c);
        }
        return unpack_q3(4u*base+index*110u,c);
    }
    let factors=unpack2x16float(weights[block]);
    let group=c/32u;
    let scales=block*4u+4u+group%4u;
    var scale=get_byte(scales);
    var bias=get_byte(scales+4u);
    if(group>=4u){
        let low=get_byte(scales+8u);
        scale=(low&15u)|((scale>>6u)<<4u);
        bias=(low>>4u)|((bias>>6u)<<4u);
    }
    let qs=weights[block+4u+c/64u*8u+c%32u/4u];
    let codes=unpack4xU8((qs>>((group%2u)*4u))&0x0f0f0f0fu);
    return vec4f(codes)*(factors.x*f32(scale&63u))-vec4f(factors.y*f32(bias&63u));
}

fn dot_down(block:u32,c:u32,input:vec4f)->f32{
    return dot(input,unpack_down(block,c));
}

fn down_partial(id:vec3u,lane:u32)->f32{
    let task=JOBS+id.y*3u;
    let assignment=u32(x[task]);
    let token=assignment/8u*STRIDE;
    let chosen=assignment%8u;
    let slot=u32(x[task+1u]);
    let row=slot*SLOT_WORDS+GATE_WORDS*2u+id.x*72u;
    var sum=0.0;
    for(var k=0u;k<2u;k++){
        let i=token+HIDDEN+chosen*512u+256u*k+lane*4u;
        sum+=dot_down(row+k*36u,lane*4u,vec4f(x[i],x[i+1u],x[i+2u],x[i+3u]));
    }
    return sum;
}

fn write_down(col:u32, task:u32, result:f32){
    let assignment=u32(x[task]);
    x[assignment/8u*STRIDE+PARTS+assignment%8u*2048u+col]=result*x[task+2u];
}

fn store_down(id:vec3u, result:f32){
    write_down(id.x,JOBS+id.y*3u,result);
}

@compute @workgroup_size(64)
fn expert_down(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let result=reduce(lane,down_partial(id,lane));
    if(lane==0u){store_down(id,result);}
}

// Indirect dispatch sizes come from the prompt planner. Its wave header
// supplies the starting job while the math stays identical to decode.
@compute @workgroup_size(64)
fn prompt_gate_up(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let id=group+vec3u(0u,u32(x[op.x]),0u);
    let pair=gate_up_partial(id,lane);
    let g=reduce(lane,pair.x);
    let u=reduce(lane,pair.y);
    if(lane==0u){store_gate_up(id,vec2f(g,u));}
}

@compute @workgroup_size(64)
fn prompt_down(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let id=group+vec3u(0u,u32(x[op.x]),0u);
    let result=reduce(lane,down_partial(id,lane));
    if(lane==0u){store_down(id,result);}
}

@compute @workgroup_size(64)
fn shared_act(@builtin(global_invocation_id) id:vec3u){
    let i=id.y*STRIDE+id.x;
    x[i+SHARED_MIX]=silu(x[i+SHARED_GATE])*x[i+SHARED_UP];
}

fn expert_sum(token:u32,col:u32)->f32 {
    let i=token+col;
    var sum=x[i+SHARED_OUT]*sigmoid(x[token+SHARED_SCALE]);
    for(var e=0u;e<8u;e++){sum+=x[i+PARTS+2048u*e];}
    return sum;
}

@compute @workgroup_size(64)
fn combine_experts(@builtin(global_invocation_id) id:vec3u) {
    let token=id.y*STRIDE;
    x[token+id.x+BLOCK]=expert_sum(token,id.x);
}

// Each channel owns all four stream updates. No later operation consumes
// the intermediate block, and the original rank summation order is retained.
@compute @workgroup_size(64)
fn combine_inject(@builtin(global_invocation_id) id:vec3u) {
    let token=id.y*STRIDE;
    let sum=expert_sum(token,id.x);
    for(var s=0u;s<4u;s++) {
        let gain=2.0*sigmoid(x[token+LOW+256u+s]*0.25);
        x[token+STREAM+s*2048u+id.x]+=gain*sum;
    }
}
