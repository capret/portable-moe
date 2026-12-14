@compute @workgroup_size(64)
fn l2_norm(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let i=id.y*STRIDE+QKV+id.x*128u+lane;
    let a=x[i];
    let b=x[i+64u];
    let scale=inverseSqrt(reduce(lane,a*a+b*b)+1e-6);
    x[i]=a*scale;
    x[i+64u]=b*scale;
}

// A few ulps of error in a run-time pow() can move a distant pool
// across the top-512 cutoff. Round the fixed inverse frequencies once.
const ROPE_FREQ = array<f32,32>(
    1.0000000000, 0.60429639024, 0.36517412725, 0.22067340691,
    0.13335214322, 0.080584218776, 0.048696752517, 0.029427271762,
    0.017782794100, 0.010746078283, 0.0064938163158, 0.0039241897585,
    0.0023713737057, 0.0014330125702, 0.00086596432336, 0.00052329911468,
    0.00031622776602, 0.00019109529750, 0.00011547819847, 0.000069783058486,
    0.000042169650343, 0.000025482967480, 0.000015399265261, 0.0000093057204093,
    0.0000056234132519, 0.0000033982083289, 0.0000020535250265, 0.0000012409377608,
    7.4989420933e-7, 4.5315836376e-7, 2.7384196343e-7, 1.6548170999e-7);

fn target_angle(pos:u32,lane:u32)->f32 {
    // Keep the trig input small even on drivers that approximate sin/cos
    // for large arguments. The high part of 2*pi is exact in FP32.
    let theta=clamp(f32(pos)*ROPE_FREQ[lane%32u],0.,3.402823466e38);
    let turns=round(theta*0.15915494309189535);
    return fma(-turns,0.001935307179586477,theta-turns*6.28125);
}
