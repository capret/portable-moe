// Two or four 16x16 tiles. Stack a second row for busy experts so
// 32 assignments share each unpacked weight.
const M_ROWS = MATRIX_ROWSu;
const M_COLS = 32u;
const PAIRED = M_ROWS == 32u;
const DEPTH = TILE_DEPTHu;
const LANES = M_ROWS * 4u;
alias ExpertA = coop_mat16x16<f16,A>;
alias ExpertB = coop_mat16x16<f16,B>;
alias ExpertC = coop_mat16x16<f32,C>;
var<workgroup> matrix_input: array<f16,M_ROWS*DEPTH>;
var<workgroup> matrix_weights: array<f16,M_COLS*DEPTH>;
var<workgroup> matrix_up: array<f16,M_COLS*DEPTH>;
var<workgroup> matrix_output: array<f32,M_ROWS*M_COLS>;
var<workgroup> matrix_up_output: array<f32,M_ROWS*M_COLS>;
var<workgroup> matrix_source: array<u32,M_ROWS>;

// Specialize the two projections at pipeline creation. All cooperative
// operations must run in uniform control flow across the subgroup.
override gate:bool = false;

// A lane supplies four adjacent weights in each 16-wide reduction step.
// With 128 lanes this covers all 32 output columns. Single tiles have
// 64 lanes, so each loads a second fragment for the other 16 columns.
struct Fragment {
    lo: vec4h,
    up: vec4h,
}

fn fragment(slot:u32, column:u32, lane:u32, k:u32)->Fragment {
    let row=column*M_COLS+lane/4u;
    let c=k%256u+lane%4u*4u;
    var v:Fragment;
    if(gate){
        let block=slot+row*168u+k/256u*21u;
        v.lo=vec4h(unpack_q2(block,c));
        v.up=vec4h(unpack_q2(block+GATE_WORDS,c));
    }else{
        v.lo=vec4h(unpack_down((slot+GATE_WORDS*2u)*4u+(row*2u+k/256u)*down_bytes(),c));
    }
    return v;
}

fn stage_fragment(lane:u32,v:Fragment){
    for(var j=0u;j<4u;j++){
        matrix_weights[lane*4u+j]=v.lo[j];
        if(gate){matrix_up[lane*4u+j]=v.up[j];}
    }
}

@compute @workgroup_size(LANES)
fn expert_tile(@builtin(workgroup_id) id:vec3u, @builtin(local_invocation_index) lane:u32,
    @builtin(subgroup_id) group:u32, @builtin(num_subgroups) count:u32) {
    // Host-planned jobs use a single wave. Indirect dispatches bind the
    // GPU planner's per-wave header through the same op as prompt_gate_up.
    var base=select(u32(x[JOBS-1u]),0u,PAIRED)*3u;
    if(op.x!=0u){base=u32(x[op.x+select(3u,2u,PAIRED)]);}
    let start=TILE_BASE+base+id.y*M_ROWS*3u;
    let slot=u32(x[start+1u])*slot_words();
    // Reuse a word outside the initial 16x16 zero tile. A separate u32
    // can shift the cooperative matrix arrays off their required alignment.
    if (lane==0u) { matrix_output[256u]=f32(count); }
    if (lane<M_ROWS) {
        // Padded jobs load a valid activation and never write output.
        let job=u32(max(0.0,x[start+lane*3u]));
        matrix_source[lane]=job/8u*STRIDE+select(HIDDEN+job%8u*512u,MIX,gate);
    }
    for (var i=lane; i<256u; i+=LANES) { matrix_output[i]=0.0; }
    let groups=u32(workgroupUniformLoad(&matrix_output[256u]));
    var a0=coopLoadT<ExpertC>(&matrix_output[0],16u);
    var a1=a0;
    var b0=a0;
    var b1=a0;
    let col=group%2u*16u;
    let first_row=group/2u*16u;
    let second=SECOND_TILE;
    let extra_col=select(16u,0u,PAIRED);
    let extra_row=select(0u,16u,PAIRED);
    let width=select(512u,2048u,gate);
    TILE_BODY
    let offset=first_row*M_COLS+col;
    coopStoreT(a0,&matrix_output[offset],M_COLS);
    if(gate){coopStoreT(b0,&matrix_up_output[offset],M_COLS);}
    if(second) {
        let other_offset=extra_row*M_COLS+col+extra_col;
        coopStoreT(a1,&matrix_output[other_offset],M_COLS);
        if(gate){coopStoreT(b1,&matrix_up_output[other_offset],M_COLS);}
    }
    workgroupBarrier();
    for(var i=lane;i<M_ROWS*M_COLS;i+=LANES) {
        let job=start+i/M_COLS*3u;
        if(x[job]>=0.0) {
            let dst=id.x*M_COLS+i%M_COLS;
            if(gate) {
                write_gate_up(dst,job,vec2f(matrix_output[i],matrix_up_output[i]));
            } else {
                write_down(dst,job,matrix_output[i]);
            }
        }
    }
}
