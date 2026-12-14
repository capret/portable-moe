// Decode has few assignments per slot. Keep the original FP32 dot order
// and reduce gate and up together, with a single barrier per tree level.
var<workgroup> decode_pairs: array<vec2f,64>;

// The interleaved path binds the host bank at 0 and the writable
// cache at 2. Regular decode keeps the existing read-only cache at 0.
@group(0) @binding(2) var<storage,read_write> expert_slots:array<u32>;
const DECODE_MISSES=JOBS+256u*3u;

fn fill_section(job:u32, index:u32, first:u32, end:u32, step:u32) {
    let expert=x[DECODE_MISSES+job];
    if(expert<0.0){return;}
    let src=u32(expert)*slot_words();
    let dst=u32(x[JOBS+job*3u+1u])*slot_words();
    for(var i=first+index;i<end;i+=step){expert_slots[dst+i]=weights[src+i];}
}

@compute @workgroup_size(256)
fn fill_gate_up(@builtin(global_invocation_id) gid:vec3u) {
    fill_section(gid.y,gid.x,0u,2u*GATE_WORDS,128u*256u);
}

fn resident_q2(block:u32,c:u32)->vec4f {
    let offset=block*4u+c/16u;
    return q2_components(expert_slots[block+20u],byte(expert_slots[offset/4u],offset),
                         expert_slots[block+4u+c/128u*8u+c%32u/4u],c);
}

fn decode_q2(row:u32, c:u32, a:vec4f, mixed:bool)->vec2f {
    if(mixed) {
        return vec2f(dot(resident_q2(row,c),a),dot(resident_q2(row+GATE_WORDS,c),a));
    }
    return vec2f(dot_q2(row,c,a),dot_q2(row+GATE_WORDS,c,a));
}

@compute @workgroup_size(64)
fn decode_gate_up(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    decode_pair(id,lane,false);
}

// Copy the disjoint down weights beside gate/up arithmetic. There are
// 128 copy groups and 512 compute groups per assignment. The following
// down dispatch observes every copy, including duplicate assignments.
@compute @workgroup_size(64)
fn overlap_gate_up(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32) {
    let group=id.x/5u;
    let kind=id.x%5u;
    if(kind==0u) {
        fill_section(id.y,group*64u+lane,2u*GATE_WORDS,slot_words(),128u*64u);
        return;
    }
    decode_pair(vec3u(group*4u+kind-1u,id.y,0u),lane,true);
}

fn decode_pair(id:vec3u,lane:u32,mixed:bool) {
    let job=JOBS+3u*id.y;
    let row=u32(x[job+1u])*slot_words()+id.x*168u;
    let c=lane*4u;
    let src=u32(x[job])/8u*STRIDE+MIX+c;
    var pair=vec2f(0.);
    for(var k=0u;k<8u;k+=4u) {
        let i=src+k*256u;
        let block=row+k*21u;
        let p0=decode_q2(block,c,activations(i),mixed);
        let p1=decode_q2(block+21u,c,activations(i+256u),mixed);
        let p2=decode_q2(block+42u,c,activations(i+512u),mixed);
        let p3=decode_q2(block+63u,c,activations(i+768u),mixed);
        pair+=p0;
        pair+=p1;
        pair+=p2;
        pair+=p3;
    }
    decode_pairs[lane]=pair;
    workgroupBarrier();
    for(var n=32u;n>0u;n>>=1u) {
        if(lane<n){decode_pairs[lane]+=decode_pairs[lane+n];}
        workgroupBarrier();
    }
    if(lane==0u){write_gate_up(id.x,job,decode_pairs[0]);}
}
