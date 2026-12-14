var<workgroup> left: array<f16,1024>;
var<workgroup> right: array<f16,1024>;
fn store_operands(i:u32,a:TileVector,b:TileVector) {
    for (var c=0u; c<4u; c++) {
        left[i*4u+c]=a[c];
        right[i*4u+c]=b[c];
    }
}

// Subgroup matrix operations run only on explicitly enabled devices with
// a 16x16x16 half input, float accumulator configuration. Each subgroup
// owns two output tiles on wave32 or all four on wave64.
alias MatrixA = coop_mat16x16<f16,A>;
alias MatrixB = coop_mat16x16<f16,B>;
alias Acc = coop_mat16x16<f32,C>;
var<workgroup> product: array<f32,1024>;

@compute @workgroup_size(64)
fn project_matrix(@builtin(workgroup_id) id:vec3u,
                  @builtin(local_invocation_index) lane:u32,
                  @builtin(subgroup_id) group:u32,
                  @builtin(num_subgroups) count:u32) {
    // Explicit uniform load lets the WGSL validator prove that every lane
    // executes the same sequence of cooperative operations.
    // Reuse a word outside the initial 16x16 zero tile. A separate u32
    // can shift the cooperative matrix arrays off their required alignment.
    if (lane==0u) { product[256u]=f32(count); }
    let groups=u32(workgroupUniformLoad(&product[256u]));
    // The first 256 elements are a zero tile until the final stores.
    for (var i=lane; i<256u; i+=64u) { product[i]=0.0; }
    workgroupBarrier();
    var c00=coopLoadT<Acc>(&product[0],16u);
    var c01=c00;
    var c10=c00;
    var c11=c00;
    // Hyperconnection down projections have 256 compressed features
    // followed by four injection gains. The last workgroup has a valid
    // 16x16 multiply but only four columns to store. Every matrix binding
    // covers exactly one weight tensor. Count its length in halfwords.
    let halfwords=select(op.z,op.z/32u*17u,op.w==8u);
    let columns=min(32u,arrayLength(&weights)*2u/halfwords-id.x*32u);
    let m=group*16u;
    for (var k=0u; k<op.z; k+=32u) {
        stage(id,lane,k,columns);
        workgroupBarrier();
        for (var s=0u; s<32u; s+=16u) {
            let a0=coopLoadT<MatrixA>(&left[m*32u+s],32u);
            let b0=coopLoad<MatrixB>(&right[s],32u);
            let b1=coopLoad<MatrixB>(&right[512u+s],32u);
            c00=coopMultiplyAdd(a0,b0,c00);
            c01=coopMultiplyAdd(a0,b1,c01);
            if (groups==1u) {
                let a1=coopLoadT<MatrixA>(&left[512u+s],32u);
                c10=coopMultiplyAdd(a1,b0,c10);
                c11=coopMultiplyAdd(a1,b1,c11);
            }
        }
        workgroupBarrier();
    }
    coopStoreT(c00,&product[m*32u],32u);
    coopStoreT(c01,&product[m*32u+16u],32u);
    if (groups==1u) {
        coopStoreT(c10,&product[512u],32u);
        coopStoreT(c11,&product[528u],32u);
    }
    workgroupBarrier();
    for (var i=lane; i<1024u; i+=64u) {
        let t=id.y*32u+i/32u;
        if (t<u32(x[273u]) && i%32u<columns) {
            x[t*STRIDE+op.y+id.x*32u+i%32u]=product[i];
        }
    }
}
