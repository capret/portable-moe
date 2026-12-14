# Qwen4 proposal vocabulary

[qwen4-mtp.txt](https://github.com/jesdga95/basalt/blob/main/data/draft-vocab/qwen4-mtp.txt) and the [MIT license](https://github.com/jesdga95/basalt/blob/main/LICENSE) come from Jesús Gulfo's Basalt project. The files are unmodified. Their upstream Git blob IDs are recorded here for reproducibility.

| File | Git blob |
| --- | --- |
| `qwen4-mtp.txt` | `5a389610fe2f1efa9e85a9cad37bed865fef72be` |
| `LICENSE` | `2edc883b8c1ff7a2538a04678b91ec078e33365d` |

The Rust build embeds the 24,000 token IDs. The native DFlash 2 drafter can add conversation tokens at runtime. See [draft vocabulary options](../../docs/guides/native.md#optional-dflash-2-decoding) and the [shortlist implementation](../../src/qwen4/draft_vocab.rs).
