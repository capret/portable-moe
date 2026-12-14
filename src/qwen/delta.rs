//! Generate fixed offsets so a shader compiler can keep the 128 independent
//! state values of one DeltaNet output channel in registers across tokens.

/// Limit the parallel FP32 summation order to the configuration that
/// passed full-model retrieval. The variable-width Radeon path produced
/// non-finite scores, and INT8 KV regressed on the 100K lookup.
pub(super) fn parallel_prompt(fixed_wave32: bool, kv: super::KvCache) -> bool {
    fixed_wave32 && kv == super::KvCache::F16
}

pub(super) fn source() -> String {
    use std::fmt::Write;
    let mut load = String::new();
    let mut predict = String::new();
    let mut update = String::new();
    let mut overlap = String::new();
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
        let next = key.replace("base+", "next+");
        writeln!(overlap,
            "s{j}=delta_update(s{j},decay,beta,residual,{key}); result=fma(s{j},{query},result); prediction=fma(s{j},{next},prediction);"
        ).unwrap();
        writeln!(save, "state[row+{j}u*128u]=s{j};").unwrap();
    }
    include_str!("kernels/delta.wgsl")
        .replace("LOAD_COLUMN", &load)
        .replace("PREDICT_COLUMN", &predict)
        .replace("OVERLAP_COLUMN", &overlap)
        .replace("UPDATE_COLUMN", &update)
        .replace("SAVE_COLUMN", &save)
}

#[test]
fn parallel_prompt_requires_validated_configuration() {
    use super::KvCache::{F16, F32, Int4, Int8};
    for format in [F16, F32, Int4, Int8] {
        assert!(!parallel_prompt(false, format));
        assert_eq!(parallel_prompt(true, format), format == F16);
    }
}
