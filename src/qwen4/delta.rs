//! Generate fixed offsets so a shader compiler can keep the 128 independent
//! state values of one DeltaNet output channel in registers across tokens.
pub(super) fn source() -> String {
    use std::fmt::Write;
    let mut load = String::new();
    let mut predict = String::new();
    let mut update = String::new();
    let mut save = String::new();
    for j in 0..128 {
        let key = format!("prompt_k[base+{}u][{}u]", j / 4, j % 4);
        let query = format!("prompt_q[base+{}u][{}u]", j / 4, j % 4);
        writeln!(load, "var s{j}=state[row+{j}u*128u];").unwrap();
        writeln!(predict, "prediction=fma(s{j},{key},prediction);").unwrap();
        writeln!(
            update,
            "s{j}=delta_update(s{j},decay,beta,residual,{key}); result=fma(s{j},{query},result);"
        )
        .unwrap();
        writeln!(save, "state[row+{j}u*128u]=s{j};").unwrap();
    }
    include_str!("kernels/delta.wgsl")
        .replace("LOAD_COLUMN", &load)
        .replace("PREDICT_COLUMN", &predict)
        .replace("UPDATE_COLUMN", &update)
        .replace("SAVE_COLUMN", &save)
}
