use burn_tensor::TensorData;
use portable_moe::gpu::{Gpu, TokenTensor};
use portable_moe::{Expert, Q4Matrix};

#[test]
#[ignore = "requires a Vulkan adapter"]
fn burn_expert_matches_reference_on_strided_and_partial_batches() {
    let gpu = Gpu::open();
    println!("Testing {} (vendor 0x{:04x})", gpu.name(), gpu.vendor());
    // Both widths cross a 32-lane x 8-weight tile and end in a partial Q4 block.
    let (width, hidden) = (263, 273);
    let weights = |rows, cols, seed| {
        let values: Vec<_> = (0..rows * cols)
            .map(|i: usize| (((i * 31 + i / 7 + seed) % 97) as f32 - 48.) / 512.)
            .collect();
        Q4Matrix::quantize(rows, cols, &values).unwrap()
    };
    let expert = Expert::new(
        weights(hidden, width, 0),
        weights(hidden, width, 3),
        weights(width, hidden, 9),
    )
    .unwrap();
    let resident = gpu.upload(&expert).unwrap();
    for batch in [1, 4, 7] {
        let values: Vec<_> = (0..batch * width)
            .map(|i| ((i * 13 % 43) as f32 - 21.) / 21.)
            .collect();
        let expected = expert.reference(&values).unwrap();
        // A transposed Burn view exercises non-contiguous input handling.
        let transposed: Vec<_> = (0..values.len())
            .map(|i| values[(i % batch) * width + i / batch])
            .collect();
        let input =
            TokenTensor::from_data(TensorData::new(transposed, [width, batch]), gpu.device())
                .transpose();
        let output = resident.forward(input).unwrap();
        assert_eq!(output.dims(), [batch, width]);
        let actual = output.into_data().into_vec::<f32>().unwrap();
        for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 + 2e-4 * b.abs(),
                "batch={batch} index={i} gpu={a} reference={b}"
            );
        }
    }
    assert!(
        resident
            .forward(TokenTensor::zeros([1, width + 1], gpu.device()))
            .is_err()
    );
}
