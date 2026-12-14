#![doc = include_str!("../README.md")]

pub mod deepseek;
mod expert;
pub mod gpu;
pub mod models;
mod quant;
pub mod qwen;
/// Compatibility path for applications built against the Qwen4-only API.
pub use qwen as qwen4;

pub use expert::Expert;
pub use quant::Q4Matrix;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid tensor shape: {0}")]
    Shape(&'static str),
    #[error("weights must be finite")]
    NonFiniteWeight,
    #[error("GPU operation failed: {0}")]
    Gpu(String),
}

pub type Result<T> = std::result::Result<T, Error>;
