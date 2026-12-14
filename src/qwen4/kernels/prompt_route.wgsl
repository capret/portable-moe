// Prompt routing shares the ranker and the scratch buffer with route.wgsl.
// Use unused output rows 1..7 during prefill. Row 0 is reserved for logits.
const CHOICES = PROMPT_BASEu;
const WAVES = CHOICES + PROMPT_HEADERSu;
const MOVES = WAVES + WAVE_WORDSu * MAX_WAVESu;
const TILES = LOGIT_OFFSETu;
const FEEDBACK = CHOICES + PROMPT_FEEDBACKu;
const RANKS = CHOICES + PROMPT_RANKSu;

// Reduce exp(-gap) around the nearest 1/1024. Accumulate the correction
// in mantissa units so shader reassociation cannot discard sub-ulp terms.
// The leading product has two 12-bit significands and is exactly representable.
fn prompt_weight(gap:f32)->f32 {
    if(gap>=80.0){return exp(-gap);}
    if(x[BATCH_INFO+2u]!=0.0) {
        if(gap<0x1p-25){return 1.0;}
        let key=bitcast<u32>(gap);
        let bucket=2u*81921u+((key-0x33000000u)>>12u);
        var lo=backing[bucket];
        var hi=backing[bucket+1u];
        while(lo<hi){
            let mid=lo+((hi-lo)/4u)*2u;
            let candidate=backing[mid];
            if(candidate==key){return bitcast<f32>(backing[mid+1u]);}
            if(candidate<key){lo=mid+2u;}else{hi=mid;}
        }
    }
    let k=u32(round(gap*1024.0));
    let z=f32(k)/1024.0-gap;
    let bits=backing[2u*k];
    let m=i32((bits&0x7fffffu)|0x800000u);
    let low=bitcast<f32>(backing[2u*k+1u]);
    let a=f32(m&0xfff000);
    let b=f32(m&0xfff);
    let h=bitcast<f32>(bitcast<u32>(z)&0xfffff000u);
    let l=z-h;
    let main=a*h;
    let integer=i32(main);
    let tail=(main-f32(integer))+(b*h+a*l+b*l)
        +low*(1.0+z)+f32(m)*z*z*(0.5+z*(1.0/6.0+z/24.0));
    let v=m+integer;
    let exponent=i32(bits>>23u);
    if(v<0x800000){
        return bitcast<f32>(u32(((exponent-2)<<23u)+2*v+i32(round(2.0*tail))));
    }
    if(v>=0x1000000){
        return bitcast<f32>(u32((exponent<<23u)+(v>>1u)+i32(round(0.5*(tail+f32(v&1))))));
    }
    return bitcast<f32>(u32(((exponent-1)<<23u)+v+i32(round(tail))));
}

// Divide two positive normal floats with round-to-nearest-even. Native
// shader division is allowed to use a reciprocal approximation.
fn prompt_ratio(a:f32,b:f32)->f32 {
    if(a<1e-36){return a/b;}
    let aa=bitcast<u32>(a);
    let bb=bitcast<u32>(b);
    var scale=(aa>>23u)+127u-(bb>>23u);
    var m=(aa&0x7fffffu)|0x800000u;
    let d=(bb&0x7fffffu)|0x800000u;
    if(m<d){m*=2u;scale--;}
    var q=0u;
    for(var j=0u;j<24u;j++){
        q=q*2u+u32(m>=d);
        m=2u*select(m,m-d,m>=d);
    }
    return bitcast<f32>(((scale-1u)<<23u)+q+u32(m>d || (m==d && (q&1u)!=0u)));
}
var<workgroup> prompt_weights:array<f32,8>;
@compute @workgroup_size(256)
fn rank_prompt(@builtin(workgroup_id) id:vec3u, @builtin(local_invocation_index) lane:u32) {
    let rank=rank_experts(id.y,lane);
    // Consecutive planner lanes read consecutive experts. Each pass needs
    // one load per row instead of scanning the eight winning IDs.
    x[RANKS+256u*id.y+lane]=f32(rank);
    if(lane<8u){prompt_weights[lane]=prompt_weight(scores[chosen[0]]-scores[chosen[lane]]);}
    workgroupBarrier();
    if(lane>=8u){return;}
    var sum=0.0;
    for(var i=0u;i<8u;i++){sum+=prompt_weights[i];}
    let offset=CHOICES+2u*(id.y*8u+lane);
    x[offset]=f32(chosen[lane]);
    let p=prompt_ratio(prompt_weights[lane],sum);
    x[offset+1u]=select(p,-1.0,atomicLoad(&invalid)!=0u);
}

// Small pools can require a second wave during verification. Keep exactly
// the same probability arithmetic as route_rows and its compact readback.
@compute @workgroup_size(256)
fn rank_grouped_window(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let rank=rank_experts(id.y,lane);
    x[RANKS+id.y*256u+lane]=f32(rank);
    if(lane!=0u){return;}
    let probability=route_weights();
    for(var k=0u;k<8u;k++){
        let offset=CHOICES+2u*(id.y*8u+k);
        x[offset]=f32(chosen[k]);
        x[offset+1u]=probability[k];
    }
}

// One lane per expert. Keys reproduce Cache::schedule, including the
// adaptive reserve for hot hits and the first-use order of one-wave prompts.
var<workgroup> demand:array<vec4u,256>; // heat, count, last, first
var<workgroup> resident:array<u32,256>;
var<workgroup> priorities:array<vec2u,256>; // heat, age by slot
var<workgroup> ordered:array<u32,256>;
// Prefix counts in wave order: scalar jobs, 32-row tiles, 16-row tiles.
var<workgroup> starts:array<vec3u,257>;
var<workgroup> reserve_count:atomic<u32>;

fn job_counts(count:u32, use_tiles:bool)->vec3u {
    if(!use_tiles || count<8u){return vec3u(count,0u,0u);}
    let tiles=(count+15u)/16u;
    return vec3u(0u,tiles/2u,tiles%2u);
}

fn colder(a:vec4u,b:vec4u)->bool {
    return a.x<b.x || (a.x==b.x && (a.y<b.y || (a.y==b.y && a.z<b.z)));
}
fn dimensions(offset:u32,groups:u32,rows:u32) {
    slots[offset]=groups;
    slots[offset+1u]=rows;
    slots[offset+2u]=1u;
}

// op = [layer map address, layer number, words per expert, copy groups].
// Binding 2 is a small indirect dispatch buffer, separate from the weights.
@compute @workgroup_size(256)
fn plan_prompt(@builtin(local_invocation_index) e:u32) {
    let rows=u32(x[BATCH_INFO]);
    let verify=rows<=8u || x[BATCH_INFO+2u]<0.0;
    let use_tiles=!verify && x[BATCH_INFO+2u]!=0.0;
    let total=rows*8u;
    let capacity=u32(x[op.x]);
    let adaptive=x[op.x+1u]!=0.0;
    let old=x[op.x+2u+e];
    var heat=u32(x[op.x+258u+e]);
    var count=0u;
    var first=total;
    var last=0u;
    for(var row=0u;row<rows;row++){
        heat=(heat*31u)>>5u;
        let k=u32(x[RANKS+256u*row+e]);
        if(k<8u){
            let i=row*8u+k;
            // Each lane owns its expert's column. Compact matches in place
            // behind the read cursor, preserving token order for tile packing.
            x[RANKS+256u*count+e]=f32(i);
            count++;
            first=min(first,i);
            last=i;
            heat+=select(8192u,65536u,verify);
        }
    }
    if(!adaptive){heat=0u;last=e;}
    let key=vec4u(heat,count,last,first);
    let hit=old>=0.0;
    demand[e]=key;
    resident[e]=u32(hit);
    if(e<capacity){priorities[e]=vec2u(0u,u32(x[op.x+514u+e]));}
    workgroupBarrier();
    // Pin all selected resident slots in wave zero, even late hits.
    if(hit){priorities[u32(old)].x=select(heat,0xffffffffu,count!=0u);}
    var unique=0u;
    var hits_total=0u;
    var hotter=0u;
    for(var j=0u;j<256u;j++){
        if(demand[j].y!=0u){
            unique++;
            hits_total+=resident[j];
            hotter+=u32(colder(key,demand[j]));
        }
    }
    let grouped=unique>capacity;
    if(grouped && adaptive && hit && count!=0u && hotter<capacity){
        atomicAdd(&reserve_count,1u);
    }
    // All hits are in wave zero. Misses are ranked in CPU upload order.
    var rank=0u;
    var begin=vec3u(0u);
    let size=job_counts(count,use_tiles);
    if(count!=0u){
        for(var j=0u;j<256u;j++){
            let a=demand[j];
            let earlier=select(a.w<first,colder(a,key),grouped);
            if(a.y!=0u && (resident[j]>u32(hit) || (resident[j]==u32(hit) && earlier))){
                rank++;
                begin+=job_counts(a.y,use_tiles);
            }
        }
        starts[rank]=begin;
        if(rank+1u==unique){starts[unique]=begin+size;}
    }
    workgroupBarrier();
    // The output head is idle. All pairs and then all singles fit in its
    // first row. Keep scalar jobs in their original, unpadded region.
    let singles=TILES+starts[unique].y*32u*3u;
    let width=capacity-min(atomicLoad(&reserve_count),capacity/2u);
    var slot=u32(max(old,0.0));
    // At least half a pool is available after the first wave.
    // All lanes enter every barrier, including unused experts and waves.
    for(var wave=0u;wave<MAX_WAVESu;wave++){
        let lo=min(unique,select(capacity+(wave-1u)*width,0u,wave==0u));
        let hi=min(unique,capacity+wave*width);
        let missing=max(lo,hits_total);
        if(e==0u){
            let start=starts[lo];
            let jobs=starts[hi]-start;
            let header=WAVES+WAVE_WORDSu*wave;
            x[header]=f32(start.x);
            x[header+1u]=f32(missing);
            // Store offsets relative to TILES so they fit exactly in f32.
            x[header+2u]=f32(start.y*32u*3u);
            x[header+3u]=f32(singles-TILES+start.z*16u*3u);
            // Distribute the transfers over the scalar gate rows. Each
            // row has 512 compute groups, then its share of the copies.
            // A wave consisting entirely of matrix tiles fills normally.
            let mixed=use_tiles && x[BATCH_INFO+2u]==2.0 && jobs.x>0u;
            let copies=select(0u,hi-missing,mixed);
            let rows=max(1u,jobs.x);
            let extra=(copies*128u+rows-1u)/rows;
            x[header+4u]=f32(copies);
            let args=wave*21u;
            dimensions(args,op.w,hi-missing);
            // The mixed fill kernel retains one workgroup per column.
            let gates=select(512u/GATE_COLUMNSu,512u,mixed);
            dimensions(args+3u,gates+extra,jobs.x);
            dimensions(args+6u,2048u/DOWN_COLUMNSu,jobs.x);
            dimensions(args+9u,16u,jobs.y);
            dimensions(args+12u,64u,jobs.y);
            dimensions(args+15u,16u,jobs.z);
            dimensions(args+18u,64u,jobs.z);
        }
        if(e<capacity && hi>missing){
            let p=priorities[e];
            var r=0u;
            for(var j=0u;j<capacity;j++){
                let q=priorities[j];
                r+=u32(q.x<p.x || (q.x==p.x && q.y<p.y));
            }
            ordered[r]=e;
        }
        workgroupBarrier();
        if(count!=0u && rank>=lo && rank<hi){
            if(!hit){slot=ordered[rank-missing];}
            priorities[slot]=vec2u(heat,256u+rank);
        }
        workgroupBarrier();
    }
    if(count==0u){return;}
    x[MOVES+2u*rank]=f32(e);
    x[MOVES+2u*rank+1u]=f32(slot);
    let feedback=select(FEEDBACK,RESULT+rows,verify)+op.y*total;
    let single=singles+begin.z*16u*3u;
    var job=select(TILES+begin.y*32u*3u,JOBS+3u*begin.x,size.x!=0u);
    for(var used=0u;used<count;used++){
        let i=u32(x[RANKS+256u*used+e]);
        let p=x[CHOICES+2u*i+1u];
        if(size.z!=0u && used==size.y*32u){job=single;}
        x[job]=f32(i);
        x[job+1u]=f32(slot);
        x[job+2u]=p;
        x[feedback+i]=select(f32(slot*256u+e),-1.0,p<0.0);
        job+=3u;
    }
    // The first row of every tile is real. Negative IDs silence unused
    // lanes, including when the final pair has only 17 assignments.
    for(var i=count;i<size.y*32u+size.z*16u;i++){x[job]=-1.0;job+=3u;}
}

@compute @workgroup_size(256)
fn fill_prompt(@builtin(global_invocation_id) gid:vec3u) {
    let i=MOVES+2u*(u32(x[op.x+1u])+gid.y);
    let src=u32(x[i])*op.z;
    let dst=u32(x[i+1u])*op.z;
    let end=select(op.z,GATE_ENDu,x[op.x+4u]!=0.0);
    for(var k=gid.x;k<end;k+=op.w*256u){slots[dst+k]=backing[src+k];}
}
