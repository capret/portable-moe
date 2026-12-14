// All slots are identity-mapped here. Split each expert column into
// 32-token slices so no invocation walks the entire prompt serially.
const COUNTS=RANKS+PROMPT_RANK_WORDSu;
const PLACEMENT=COUNTS+PROMPT_COUNT_WORDSu;

@compute @workgroup_size(256)
fn resident_count(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) e:u32){
    let first=group.y*32u;
    let rows=min(32u,u32(x[BATCH_INFO])-first);
    var count=0u;
    for(var i=0u;i<rows;i++){
        count+=u32(x[RANKS+(first+i)*256u+e]<8.);
    }
    x[COUNTS+group.y*256u+e]=f32(count);
}

// Assign one span per expert and one prefix per slice. Keep token order
// within an expert, including pairs followed by a partial single tile.
@compute @workgroup_size(256)
fn resident_plan(@builtin(local_invocation_index) e:u32){
    let chunks=(u32(x[BATCH_INFO])+31u)/32u;
    var count=0u;
    for(var i=0u;i<chunks;i++){
        let index=COUNTS+i*256u+e;
        let n=u32(x[index]);
        x[index]=f32(count);
        count+=n;
    }
    let size=job_counts(count,x[BATCH_INFO+2u]!=0.);
    starts[e]=size;
    workgroupBarrier();
    var begin=vec3u(0u);
    var total=vec3u(0u);
    for(var i=0u;i<256u;i++){
        if(i<e){begin+=starts[i];}
        total+=starts[i];
    }
    if(e==0u){
        x[WAVES]=0.;
        x[WAVES+1u]=0.;
        x[WAVES+2u]=0.;
        x[WAVES+3u]=f32(total.y*96u);
        x[WAVES+4u]=0.;
        dimensions(0u,op.w,0u);
        dimensions(3u,512u/GATE_COLUMNSu,total.x);
        dimensions(6u,2048u/DOWN_COLUMNSu,total.x);
        dimensions(9u,16u,total.y);
        dimensions(12u,64u,total.y);
        dimensions(15u,16u,total.z);
        dimensions(18u,64u,total.z);
    }
    // Only offsets relative to TILES or JOBS fit in f32 for every context.
    let pos=PLACEMENT+3u*e;
    let pair_rows=size.y*32u;
    let single=total.y*32u+begin.z*16u;
    x[pos]=f32(select(begin.y*32u,begin.x,size.x!=0u));
    x[pos+1u]=f32(select(pair_rows,0xffffu,size.x!=0u));
    x[pos+2u]=f32(single);
    for(var j=count;j<pair_rows+size.z*16u;j++){
        let index=select(begin.y*32u+j,single+j-pair_rows,j>=pair_rows);
        x[TILES+index*3u]=-1.;
    }
}

@compute @workgroup_size(256)
fn resident_scatter(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) e:u32){
    let n=u32(x[BATCH_INFO]);
    let first=group.y*32u;
    let rows=min(32u,n-first);
    let pos=PLACEMENT+3u*e;
    let start=u32(x[pos]);
    let pairs=u32(x[pos+1u]);
    let single=u32(x[pos+2u]);
    var offset=u32(x[COUNTS+group.y*256u+e]);
    let feedback=FEEDBACK+op.y*n*8u;
    for(var i=0u;i<rows;i++){
        let row=first+i;
        let rank=u32(x[RANKS+row*256u+e]);
        if(rank<8u){
            let assignment=row*8u+rank;
            let index=select(start+offset,single+offset-pairs,offset>=pairs);
            let job=select(TILES,JOBS,pairs==0xffffu)+index*3u;
            let p=x[CHOICES+2u*assignment+1u];
            x[job]=f32(assignment);
            x[job+1u]=f32(e);
            x[job+2u]=p;
            x[feedback+assignment]=select(f32(e*257u),-1.,p<0.);
            offset++;
        }
    }
}
