var<workgroup> left: array<TileVector,264>;
var<workgroup> right: array<TileVector,264>;

fn store_operands(i:u32,a:TileVector,b:TileVector) {
    // A pad per four rows keeps adjacent 4x4 tiles from starting on
    // the same workgroup memory bank.
    let dst=i+i/32u;
    left[dst]=a;
    right[dst]=b;
}

// Each lane computes a 4x4 tile. Even when the operands are stored in
// half precision, all dot products and running sums use f32.
@compute @workgroup_size(64)
fn project_tiled(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32) {
    let m=lane/8u*4u;
    let n=lane%8u*4u;
    var acc0=vec4f(0.0);
    var acc1=vec4f(0.0);
    var acc2=vec4f(0.0);
    var acc3=vec4f(0.0);
    for (var k=0u; k<op.z; k+=32u) {
        stage(id,lane,k,32u);
        workgroupBarrier();
        for (var c=0u; c<8u; c++) {
            let ai=m*8u+m/4u+c;
            let bi=n*8u+n/4u+c;
            let b0=vec4f(right[bi]);
            let b1=vec4f(right[bi+8u]);
            let b2=vec4f(right[bi+16u]);
            let b3=vec4f(right[bi+24u]);
            let a0=vec4f(left[ai+0u]);
            acc0+=vec4f(dot(a0,b0),dot(a0,b1),dot(a0,b2),dot(a0,b3));
            let a1=vec4f(left[ai+8u]);
            acc1+=vec4f(dot(a1,b0),dot(a1,b1),dot(a1,b2),dot(a1,b3));
            let a2=vec4f(left[ai+16u]);
            acc2+=vec4f(dot(a2,b0),dot(a2,b1),dot(a2,b2),dot(a2,b3));
            let a3=vec4f(left[ai+24u]);
            acc3+=vec4f(dot(a3,b0),dot(a3,b1),dot(a3,b2),dot(a3,b3));
        }
        workgroupBarrier();
    }
    let t=id.y*32u+m;
    let count=u32(x[273u]);
    let dst=t*STRIDE+op.y+id.x*32u+n;
    if (t+0u<count) { write4(dst+0u*STRIDE,acc0); }
    if (t+1u<count) { write4(dst+1u*STRIDE,acc1); }
    if (t+2u<count) { write4(dst+2u*STRIDE,acc2); }
    if (t+3u<count) { write4(dst+3u*STRIDE,acc3); }
}

fn write4(i:u32, v:vec4f) {
    x[i]=v.x;
    x[i+1u]=v.y;
    x[i+2u]=v.z;
    x[i+3u]=v.w;
}
