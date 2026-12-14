// One workgroup computes 32 tokens by 32 output features, reducing K in
// blocks of 32. The GGUF weights stay compressed outside this workgroup.
// Both operands use row-major storage. A weight row becomes a column of B.
alias TileVector = vec4<TILE_SCALAR>;
fn stage(id:vec3u, lane:u32, k:u32, columns:u32) {
    let count = u32(x[273u]);
    for (var i=lane; i<256u; i+=64u) {
        let row=i/8u;
        let col=k+i%8u*4u;
        // Pad with a valid row. Outputs for the extra tokens are discarded.
        let t=min(id.y*32u+row,count-1u);
        let a=TileVector(activations(t*STRIDE+op.x+col));
        let channel=id.x*32u+min(row,columns-1u);
        let b=TileVector(load_weights(channel*op.z+col));
        store_operands(i,a,b);
    }
}
