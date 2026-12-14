// The CPU supplies the inverse slot map and an ordered list of victims.
// One assignment per (token, top-8 rank), up to 256 per shared window.
@group(0) @binding(0) var<storage, read> backing: array<u32>;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> slots: array<u32>;
// [map offset, feedback offset, words per slot, copy workgroups per expert]
@group(0) @binding(3) var<uniform> op: vec4u;
const JOBS = JOB_OFFSETu;
const MISSES = JOBS + 256u * 3u;
override block_rank:bool = false;
// Only the routing benchmark enables packed moves. Keep the production
// grid parallel across all assignments, with an early return for hits.
const MOVE_COUNT = MISSES + 256u;
override pack_moves:bool = false;
const RESULT = RESULT_OFFSETu;
const STRIDE = TOKEN_STRIDEu;
const BATCH_INFO = BATCH_INFO_OFFSETu;
var<workgroup> scores: array<f32,256>;
var<workgroup> chosen: array<u32,8>;
var<workgroup> invalid: atomic<u32>;

// Compare four scores at once. Earlier IDs also win on equality, so
// signed zeros and exact ties follow the scalar ordering.
fn outrank(j:u32, lane:u32, v:vec4f)->vec4u {
    let values=vec4f(scores[j],scores[j+1u],scores[j+2u],scores[j+3u]);
    let earlier=vec4u(j)+vec4u(0,1,2,3)<vec4u(lane);
    return select(vec4u(values>v),vec4u(values>=v),earlier);
}

fn rank_experts(row:u32, lane:u32)->u32 {
    let score=x[row*STRIDE+lane];
    let bad=(bitcast<u32>(score)&0x7f800000u)==0x7f800000u;
    if(bad){atomicStore(&invalid,1u);}
    scores[lane]=select(score,0.0,bad);
    workgroupBarrier();
    // Rank by descending logit and then ascending expert ID, including ties.
    let v=scores[lane];
    var rank=0u;
    if(block_rank){
        var tally=vec4u(0);
        for(var j=0u;j<256u;j+=16u){
            tally+=outrank(j,lane,vec4f(v))+outrank(j+4u,lane,vec4f(v))
                +outrank(j+8u,lane,vec4f(v))+outrank(j+12u,lane,vec4f(v));
        }
        rank=dot(tally,vec4u(1));
    }else{
        for(var j=0u;j<256u;j++){
            rank+=u32(scores[j]>v || (scores[j]==v && j<lane));
        }
    }
    if(rank<8u){chosen[rank]=lane;}
    workgroupBarrier();
    return rank;
}

// Use the same top-eight normalization for every target window width.
fn route_weights()->array<f32,8> {
    var probability:array<f32,8>;
    var sum=0.0;
    for(var k=0u;k<8u;k++){
        probability[k]=exp(scores[chosen[k]]-scores[chosen[0]]);
        sum+=probability[k];
    }
    for(var k=0u;k<8u;k++){
        probability[k]=select(probability[k]/sum,-1.0,atomicLoad(&invalid)!=0u);
    }
    return probability;
}

@compute @workgroup_size(256)
fn route_one(@builtin(local_invocation_index) lane:u32) {
    _ = rank_experts(0u,lane);
    if(lane!=0u){return;}
    let probability=route_weights();
    var hit:array<f32,8>;
    for(var k=0u;k<8u;k++){hit[k]=x[op.x+chosen[k]];}
    var next=op.x+256u;
    var moves=0u;
    for(var k=0u;k<8u;k++){
        var slot=hit[k];
        let miss=slot<0.0;
        if(miss){
            loop {
                slot=x[next];
                next++;
                var pinned=false;
                for(var i=0u;i<8u;i++){pinned=pinned || hit[i]==slot;}
                if(!pinned || next>=op.x+264u){break;}
            }
        }
        let job=JOBS+3u*k;
        x[job]=f32(k);
        x[job+1u]=slot;
        x[job+2u]=probability[k];
        if(pack_moves){
            if(miss){
                x[MISSES+moves]=slot*256.0+f32(chosen[k]);
                moves++;
            }
        }else{
            x[MISSES+k]=select(-1.0,f32(chosen[k]),miss);
        }
        // Each ID/slot pair is an exactly representable integer.
        x[op.y+k]=select(slot*256.0+f32(chosen[k]),-1.0,atomicLoad(&invalid)!=0u);
    }
    if(pack_moves){x[MOVE_COUNT]=f32(moves);}
}

// Pass 1: one independent workgroup per row. The second job word holds
// the expert ID until plan_window replaces it with the assigned slot.
@compute @workgroup_size(256)
fn route_rows(@builtin(workgroup_id) id:vec3u, @builtin(local_invocation_index) lane:u32) {
    rank_row(id.y,lane,0u);
}

// A fully resident pool permanently stores expert i in slot i. Emit the
// final feedback directly, without a slot map or a window planning pass.
@compute @workgroup_size(256)
fn route_resident(@builtin(workgroup_id) id:vec3u, @builtin(local_invocation_index) lane:u32,
                  @builtin(num_workgroups) groups:vec3u) {
    rank_row(id.y,lane,groups.y);
}

fn rank_row(row:u32,lane:u32,resident_rows:u32) {
    _ = rank_experts(row,lane);
    if(lane!=0u){return;}
    let probability=route_weights();
    for(var k=0u;k<8u;k++){
        let assignment=row*8u+k;
        let job=JOBS+3u*assignment;
        x[job]=f32(assignment);
        x[job+1u]=f32(chosen[k]);
        x[job+2u]=probability[k];
        if(resident_rows>0u){
            let feedback=RESULT+(op.y-RESULT)*resident_rows+assignment;
            x[feedback]=select(f32(chosen[k]*257u),-1.0,probability[k]<0.0);
        }
    }
}

var<workgroup> ids:array<u32,256>;
var<workgroup> hits:array<f32,256>;
var<workgroup> first_miss:array<u32,256>;
var<workgroup> available:array<u32,256>;
var<workgroup> free_slots:array<f32,256>;

// Pass 2: one group owns the full window. Compact unpinned victims and
// pair them with unique misses in first-use order, exactly as Cache::lookup.
@compute @workgroup_size(64)
fn plan_window(@builtin(local_invocation_index) lane:u32) {
    assign_window(lane);
}
@compute @workgroup_size(256)
fn plan_wide(@builtin(local_invocation_index) lane:u32) {
    assign_window(lane);
}
fn assign_window(lane:u32) {
    let rows=u32(x[BATCH_INFO]);
    let count=rows*8u;
    let job=JOBS+3u*lane;
    var victim=-1.0;
    if(lane<count){
        let expert=u32(x[job+1u]);
        ids[lane]=expert;
        hits[lane]=x[op.x+expert];
        victim=x[op.x+256u+lane];
    }
    workgroupBarrier();
    var owner=lane;
    if(lane<count){
        var pinned=false;
        for(var i=0u;i<count;i++){
            pinned=pinned || hits[i]==victim;
            if(ids[i]==ids[lane]){owner=min(owner,i);}
        }
        first_miss[lane]=u32(hits[lane]<0.0 && owner==lane);
        available[lane]=u32(!pinned);
    }
    workgroupBarrier();
    if(lane<count && available[lane]!=0u){
        var rank=0u;
        for(var i=0u;i<lane;i++){rank+=available[i];}
        free_slots[rank]=victim;
    }
    workgroupBarrier();
    if(lane>=count){return;}
    var slot=hits[lane];
    if(slot<0.0){
        var rank=0u;
        for(var i=0u;i<owner;i++){rank+=first_miss[i];}
        slot=free_slots[rank];
        if(pack_moves && owner==lane){x[MISSES+rank]=slot*256.0+f32(ids[lane]);}
    }
    x[job+1u]=slot;
    if(pack_moves){
        if(lane==0u){
            var total=0u;
            for(var i=0u;i<count;i++){total+=first_miss[i];}
            x[MOVE_COUNT]=f32(total);
        }
    }else{
        x[MISSES+lane]=select(-1.0,f32(ids[lane]),first_miss[lane]!=0u);
    }
    // Results are [token IDs][layer][token][rank] in one readback.
    let feedback=RESULT+(op.y-RESULT)*rows+lane;
    x[feedback]=select(slot*256.0+f32(ids[lane]),-1.0,x[job+2u]<0.0);
}

// Use u32 throughout. Packed quantized data may contain arbitrary NaN bits.
@compute @workgroup_size(256)
fn fill_slots(@builtin(global_invocation_id) gid:vec3u) {
    if(pack_moves){
        // A fixed grid stripes the unique misses. No grid dimension for
        // cache hits or duplicates, and no indirect dispatch or CPU fence.
        let count=u32(x[MOVE_COUNT]);
        for(var k=0u;k<count;k++){
            let packed=u32(x[MISSES+k]);
            let src=(packed%256u)*op.z;
            let dst=(packed/256u)*op.z;
            for(var i=gid.x;i<op.z;i+=op.w*256u){slots[dst+i]=backing[src+i];}
        }
        return;
    }
    let expert=x[MISSES+gid.y];
    if(expert<0.0){return;}
    let src=u32(expert)*op.z;
    let dst=u32(x[JOBS+gid.y*3u+1u])*op.z;
    for(var i=gid.x;i<op.z;i+=op.w*256u){slots[dst+i]=backing[src+i];}
}
