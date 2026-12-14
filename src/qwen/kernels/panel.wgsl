// Store each FP16 16x16 operand contiguously for the cooperative loads.
// Binding 2 normally stores layer state. Dense projections never use it.
// The packer writes four adjacent halves in one store. The product
// entry points see the same storage as scalar cooperative operands.
@group(0) @binding(2) var<storage,read_write> packed_tiles:array<vec4h>;
@group(0) @binding(2) var<storage,read_write> operands:array<f16>;

fn panel_columns() -> u32 {
    let halfwords=select(op.z,op.z/32u*17u,op.w==8u);
    return arrayLength(&weights)*2u/halfwords;
}

@compute @workgroup_size(64)
fn pack_panel(@builtin(global_invocation_id) id:vec3u) {
    let n=u32(x[273u]);
    let m=(n+31u)&~31u;
    let c=id.x*4u;
    var v:vec4h;
    if(id.y<m) {
        v=vec4h(activations(min(id.y,n-1u)*STRIDE+op.x+c));
    } else {
        let col=min(id.y-m,panel_columns()-1u);
        v=vec4h(load_weights(col*op.z+c));
    }
    let start=(id.y/16u*op.z+c/16u*16u)*16u+id.y%16u*16u+c%16u;
    packed_tiles[start/4u]=v;
}

alias MatrixA=coop_mat16x16<f16,A>;
alias MatrixB=coop_mat16x16<f16,B>;
alias Acc=coop_mat16x16<f32,C>;
var<workgroup> product:array<f32,1024>;

// Cooperating subgroups share the same panel. One subgroup owns two
// 16×16 accumulators on wave32 and four on wave64.
@compute @workgroup_size(64)
fn project_panel(@builtin(workgroup_id) id:vec3u,
                  @builtin(local_invocation_index) lane:u32,
                  @builtin(subgroup_id) group:u32,
                  @builtin(num_subgroups) count:u32) {
    if(lane==0u){product[256u]=f32(count);}
    let groups=u32(workgroupUniformLoad(&product[256u]));
    for(var i=lane;i<256u;i+=64u){product[i]=0.;}
    workgroupBarrier();
    var c00=coopLoadT<Acc>(&product[0],16u);
    var c01=c00;
    var c10=c00;
    var c11=c00;
    let n=u32(x[273u]);
    let row=group*16u;
    let a=(id.y*32u+row)*op.z;
    let b=(((n+31u)&~31u)+id.x*32u)*op.z;
    // Independent loads from four consecutive K tiles can overlap.
    // Matrix projections have widths divisible by 256. With one
    // subgroup the same B fragments feed the lower 16 rows too.
    for(var k=0u;k<op.z;k+=64u){
        let a0=coopLoadT<MatrixA>(&operands[a+16u*k+0u],16u);
        let b00=coopLoad<MatrixB>(&operands[b+16u*k+0u],16u);
        let b01=coopLoad<MatrixB>(&operands[b+16u*op.z+16u*k+0u],16u);
        let a1=coopLoadT<MatrixA>(&operands[a+16u*k+256u],16u);
        let b10=coopLoad<MatrixB>(&operands[b+16u*k+256u],16u);
        let b11=coopLoad<MatrixB>(&operands[b+16u*op.z+16u*k+256u],16u);
        let a2=coopLoadT<MatrixA>(&operands[a+16u*k+512u],16u);
        let b20=coopLoad<MatrixB>(&operands[b+16u*k+512u],16u);
        let b21=coopLoad<MatrixB>(&operands[b+16u*op.z+16u*k+512u],16u);
        let a3=coopLoadT<MatrixA>(&operands[a+16u*k+768u],16u);
        let b30=coopLoad<MatrixB>(&operands[b+16u*k+768u],16u);
        let b31=coopLoad<MatrixB>(&operands[b+16u*op.z+16u*k+768u],16u);
        c00=coopMultiplyAdd(a0,b00,c00);
        c01=coopMultiplyAdd(a0,b01,c01);
        c00=coopMultiplyAdd(a1,b10,c00);
        c01=coopMultiplyAdd(a1,b11,c01);
        c00=coopMultiplyAdd(a2,b20,c00);
        c01=coopMultiplyAdd(a2,b21,c01);
        c00=coopMultiplyAdd(a3,b30,c00);
        c01=coopMultiplyAdd(a3,b31,c01);
        if(groups==1u){
            let e0=coopLoadT<MatrixA>(&operands[a+16u*op.z+16u*k+0u],16u);
            let e1=coopLoadT<MatrixA>(&operands[a+16u*op.z+16u*k+256u],16u);
            let e2=coopLoadT<MatrixA>(&operands[a+16u*op.z+16u*k+512u],16u);
            let e3=coopLoadT<MatrixA>(&operands[a+16u*op.z+16u*k+768u],16u);
            c10=coopMultiplyAdd(e0,b00,c10);
            c11=coopMultiplyAdd(e0,b01,c11);
            c10=coopMultiplyAdd(e1,b10,c10);
            c11=coopMultiplyAdd(e1,b11,c11);
            c10=coopMultiplyAdd(e2,b20,c10);
            c11=coopMultiplyAdd(e2,b21,c11);
            c10=coopMultiplyAdd(e3,b30,c10);
            c11=coopMultiplyAdd(e3,b31,c11);
        }
    }
    coopStoreT(c00,&product[row*32u],32u);
    coopStoreT(c01,&product[row*32u+16u],32u);
    if(groups==1u){
        coopStoreT(c10,&product[512u],32u);
        coopStoreT(c11,&product[528u],32u);
    }
    workgroupBarrier();
    let columns=panel_columns();
    for(var i=lane;i<1024u;i+=64u){
        let t=id.y*32u+i/32u;
        let col=id.x*32u+i%32u;
        if(t<n && col<columns){x[t*STRIDE+op.y+col]=product[i];}
    }
}

// On fixed 32-lane hardware use one subgroup for narrow projections
// and two for wide ones. Fetch two K tiles together without changing
// the FP32 accumulation order. The packer pads to multiples of 32.
var<workgroup> tile_narrow:array<f32,512>;
@compute @workgroup_size(32)
fn project_narrow(@builtin(workgroup_id) id:vec3u,
                  @builtin(local_invocation_index) lane:u32) {
    for(var i=lane;i<256u;i+=32u){tile_narrow[i]=0.;}
    workgroupBarrier();
    let zero=coopLoadT<Acc>(&tile_narrow[0],16u);
    var c00=zero;
    var c01=zero;
    let rows=u32(x[273u]);
    let columns=panel_columns();
    let a=id.y*16u*op.z;
    let b=(((rows+31u)&~31u)+id.x*32u)*op.z;
    for(var k=0u;k<op.z;k+=32u){
        let a00=coopLoadT<MatrixA>(&operands[a+16u*k],16u);
        let b00=coopLoad<MatrixB>(&operands[b+16u*k],16u);
        let b01=coopLoad<MatrixB>(&operands[b+16u*op.z+16u*k],16u);
        let a10=coopLoadT<MatrixA>(&operands[a+16u*k+256u],16u);
        let b10=coopLoad<MatrixB>(&operands[b+16u*k+256u],16u);
        let b11=coopLoad<MatrixB>(&operands[b+16u*op.z+16u*k+256u],16u);
        c00=coopMultiplyAdd(a00,b00,c00);
        c01=coopMultiplyAdd(a00,b01,c01);
        c00=coopMultiplyAdd(a10,b10,c00);
        c01=coopMultiplyAdd(a10,b11,c01);
    }
    coopStoreT(c00,&tile_narrow[0u],32u);
    coopStoreT(c01,&tile_narrow[16u],32u);
    workgroupBarrier();
    for(var i=lane;i<512u;i+=32u){
        let t=id.y*16u+i/32u;
        let col=id.x*32u+i%32u;
        if(t<rows && col<columns){x[t*STRIDE+op.y+col]=tile_narrow[i];}
    }
}

// Host dispatch requires a multiple of 64 output channels.
var<workgroup> tile_wide:array<f32,2048>;
@compute @workgroup_size(64)
fn project_wide(@builtin(workgroup_id) id:vec3u,
                  @builtin(local_invocation_index) lane:u32,
                  @builtin(subgroup_id) g:u32) {
    for(var i=lane;i<256u;i+=64u){tile_wide[i]=0.;}
    workgroupBarrier();
    let zero=coopLoadT<Acc>(&tile_wide[0],16u);
    var c00=zero;
    var c01=zero;
    var c02=zero;
    var c03=zero;
    let rows=u32(x[273u]);
    let columns=panel_columns();
    let row=g*16u;
    let a=(id.y*32u+row)*op.z;
    let b=(((rows+31u)&~31u)+id.x*64u)*op.z;
    for(var k=0u;k<op.z;k+=32u){
        let a00=coopLoadT<MatrixA>(&operands[a+16u*k],16u);
        let b00=coopLoad<MatrixB>(&operands[b+16u*k],16u);
        let b01=coopLoad<MatrixB>(&operands[b+16u*op.z+16u*k],16u);
        let b02=coopLoad<MatrixB>(&operands[b+32u*op.z+16u*k],16u);
        let b03=coopLoad<MatrixB>(&operands[b+48u*op.z+16u*k],16u);
        let a10=coopLoadT<MatrixA>(&operands[a+16u*k+256u],16u);
        let b10=coopLoad<MatrixB>(&operands[b+16u*k+256u],16u);
        let b11=coopLoad<MatrixB>(&operands[b+16u*op.z+16u*k+256u],16u);
        let b12=coopLoad<MatrixB>(&operands[b+32u*op.z+16u*k+256u],16u);
        let b13=coopLoad<MatrixB>(&operands[b+48u*op.z+16u*k+256u],16u);
        c00=coopMultiplyAdd(a00,b00,c00);
        c01=coopMultiplyAdd(a00,b01,c01);
        c02=coopMultiplyAdd(a00,b02,c02);
        c03=coopMultiplyAdd(a00,b03,c03);
        c00=coopMultiplyAdd(a10,b10,c00);
        c01=coopMultiplyAdd(a10,b11,c01);
        c02=coopMultiplyAdd(a10,b12,c02);
        c03=coopMultiplyAdd(a10,b13,c03);
    }
    coopStoreT(c00,&tile_wide[row*64u],64u);
    coopStoreT(c01,&tile_wide[row*64u+16u],64u);
    coopStoreT(c02,&tile_wide[row*64u+32u],64u);
    coopStoreT(c03,&tile_wide[row*64u+48u],64u);
    workgroupBarrier();
    for(var i=lane;i<2048u;i+=64u){
        let t=id.y*32u+i/64u;
        let col=id.x*64u+i%64u;
        if(t<rows && col<columns){x[t*STRIDE+op.y+col]=tile_wide[i];}
    }
}
