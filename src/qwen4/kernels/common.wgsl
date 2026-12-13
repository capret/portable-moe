// A batch uses separate token workspaces. State is private to each layer.
// op = [input offset, output offset, row width, GGUF type] for matrix ops.
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(3) var<uniform> op: vec4<u32>;

const STRIDE = 131072u;
const POSITION = 256u;
const STREAM = 512u;
const NORM = 8704u;
const LOW = 16896u;
const GATES = 17156u;
const MIX = 25600u;
const BLOCK = 27648u;
const QKV = 30000u;
const BA = 42288u;
const ATTN = 43008u;
const PLE = 49152u;
const KEY = 51200u;
const HIDDEN = 60000u;
const PARTS = 64096u;
const SHARED_GATE = 81000u;
const SHARED_UP = 81512u;
const SHARED_MIX = 82024u;
const SHARED_OUT = 82536u;
const SHARED_SCALE = 84584u;
// Substituted at pipeline creation. Jobs are triples of (token * 8 + rank, slot, probability).
const JOBS = JOB_OFFSETu;
const LOGITS = LOGIT_OFFSETu;

fn sigmoid(v:f32)->f32 { return 1.0 / (1.0 + exp(-v)); }
fn silu(v:f32)->f32 { return v*sigmoid(v); }
fn fp(i:u32)->f32 { return bitcast<f32>(weights[i]); }
fn bf(i:u32)->f32 {
    return bitcast<f32>((weights[i/2u] << (16u - 16u*(i%2u))) & 0xffff0000u);
}
fn byte(word:u32, idx:u32)->u32 { return (word >> ((idx%4u)*8u)) & 255u; }
fn get_byte(off:u32)->u32 {return byte(weights[off/4u],off);}

var<workgroup> sums:array<f32,64>;
fn reduce(lane:u32, v:f32)->f32 {
    sums[lane]=v;
    workgroupBarrier();
    for(var n=32u;n>0u;n>>=1u){
        if(lane<n){sums[lane]+=sums[lane+n];}
        workgroupBarrier();
    }
    let result=sums[0];
    workgroupBarrier();
    return result;
}

fn activations(i:u32)->vec4f{
    return vec4f(x[i],x[i+1u],x[i+2u],x[i+3u]);
}
