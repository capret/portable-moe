// Short Q8_0 verification projections. Each 64-lane workgroup stages
// eight token rows and 32 output channels per step. The upper eight
// rows of A are zero-initialized and never contribute to a stored row.
alias VerifyA = coop_mat16x16<f16,A>;
alias VerifyB = coop_mat16x16<f16,B>;
alias VerifyC = coop_mat16x16<f32,C>;
const K = VERIFY_Ku;
var<workgroup> input_tile: array<f16,16u*K>;
var<workgroup> weight_tile: array<f16,32u*K>;
var<workgroup> result_tile: array<f32,512>;

@compute @workgroup_size(64)
fn verify_matrix(@builtin(workgroup_id) id:vec3u,
                 @builtin(local_invocation_index) lane:u32,
                 @builtin(subgroup_id) group:u32,
                 @builtin(num_subgroups) count:u32) {
    // Reuse a word outside the initial 16x16 zero tile. A separate u32
    // can shift the cooperative matrix arrays off their required alignment.
    if (lane==0u) { result_tile[256u]=f32(count); }
    let groups=u32(workgroupUniformLoad(&result_tile[256u]));
    let head=op.y>=LOGITS;
    let offset=select(0u,u32(x[274u]),head);
    let rows=u32(x[273u])-offset;
    let col=id.x*32u;
    let o=group*16u;
    var a=coopLoadT<VerifyC>(&result_tile[0],16u);
    var b=a;
    for(var k=0u;k<op.z;k+=K){
        for(var i=lane*4u;i<8u*K;i+=256u){
            let t=offset+min(i/K,rows-1u);
            let v=vec4h(activations(t*STRIDE+op.x+k+i%K));
            for(var j=0u;j<4u;j++){input_tile[i+j]=v[j];}
        }
        for(var i=lane*4u;i<32u*K;i+=256u){
            let w=vec4h(load_weights((col+i/K)*op.z+k+i%K));
            for(var j=0u;j<4u;j++){weight_tile[i+j]=w[j];}
        }
        workgroupBarrier();
        for(var s=0u;s<K;s+=16u){
            let l=coopLoadT<VerifyA>(&input_tile[s],K);
            let r=coopLoad<VerifyB>(&weight_tile[o*K+s],K);
            a=coopMultiplyAdd(l,r,a);
            if(groups==1u){
                let r1=coopLoad<VerifyB>(&weight_tile[16u*K+s],K);
                b=coopMultiplyAdd(l,r1,b);
            }
        }
        workgroupBarrier();
    }
    coopStoreT(a,&result_tile[o],32u);
    if(groups==1u){coopStoreT(b,&result_tile[16],32u);}
    workgroupBarrier();
    let step=select(STRIDE,248320u,head);
    for(var i=lane;i<rows*32u;i+=64u){
        x[(i/32u)*step+op.y+col+i%32u]=result_tile[i];
    }
}
