# Host-visible KV pages for native Qwen4

Use **Load model → Host KV budget (MiB)** to trade some attention speed for more context or more GPU space for weights. The default is **0**, which retains the single-buffer path. A larger value gives the GPU direct access to overflow pages in host-visible storage. It can also increase bus traffic, especially during prefill.

```powershell
cargo run --locked --release -- console --native --kv-cache int8 --kv-host-mib 256 --max-running auto --context auto --start-unloaded
```

The native CLI accepts the same `--kv-host-mib` flag. In Rust set `LoadOptions::kv_host_mib`. The console accepts `{"load":true,"context":"auto","max_running":"auto","kv_cache":"int8","kv_host_mib":256}` at `POST /api/model`. Set the field to zero to disable it. Changes require unloading, which clears GPU prefixes.

## Planning

- With a **fixed** context, the budget assigns up to that much of the selected capacity to host storage. It keeps at least one 64-token page on the GPU. A large budget and a short fixed context can place almost all pages in host memory.
- With **automatic** sizing, the planner can add host capacity to the GPU budget on discrete adapters. It accounts for the full page table, long-context scratch, the extra GPU layer during resize and each buffer's binding limit. On unified memory it charges both tiers to the same budget. Without memory telemetry the conservative 8,192-token fallback remains.
- The budget applies across all attention layers and includes FP32 sparse keys. The sequential console splits it across two independent arenas. The native single-chat CLI and the continuous scheduler each have one arena. Budgets round down to whole pages per arena, capped at the device binding limit. A positive budget smaller than one page per arena is rejected. Weights, DFlash rings, recurrent state and workspaces are separate.
- A budget limits live page payload. Buffer growth can temporarily require another layer in the growing tier. Leave system RAM for the OS, model and expert banks. The planner does not measure free system RAM or move pages in response to other applications.

## Runtime

The [pool](../../src/qwen4/pages.rs) reserves capacity before admission. Each logical page has one physical ID shared across ten attention layers. Initial allocation uses the lowest available ID, so free GPU pages are used first. [Automatic KV migration](kv-migration.md) can change the physical ID between decode steps. The GPU and host arenas grow independently. Their backing is released when all reservations and retained prefixes are gone. Sequential sessions allocate their full buffers at load.

The [second binding](../../src/qwen4/device/kv.rs) is enabled only for the six target kernels that access KV or the sparse index. The [shader](../../src/qwen4/kernels/host_kv.wgsl) directs each access to the appropriate tier using a fixed word offset. It reads the selected keys and values directly and preserves the existing FP32, FP16, INT8 or [experimental INT4](elastic-serving.md) representation. Prefix reuse and speculative rewrites use the same mapping. The GPU performs attention on both tiers. Fixed placement leaves page mappings unchanged until release.

Host storage uses wgpu `MAP_READ | STORAGE` buffers with copy support. On the project's Vulkan backend this requests host-cached allocations. Actual physical placement is driver-dependent. The reported sizes count buffer payloads and exclude allocator overhead. The device must expose `MAPPABLE_PRIMARY_BUFFERS` and four storage bindings per compute stage. Unsupported devices get a load error with instructions to disable offload. The default path has no extra binding or feature requirement.

## Monitoring

The console overview shows GPU and host token capacity. **Slots** shows separate allocated bytes, live host pages and migration counters when enabled. The same information is available from `GET /api/state`.

| Field under `native` | Meaning |
| --- | --- |
| `kv_host_mib` | Requested host budget, persisted across reloads |
| `context_plan.gpu_rows` | GPU positions per arena after page rounding |
| `context_plan.host_attention_bytes` | Full planned host payload across all arenas |
| `context_plan.attention_reserve_bytes` | Charged device capacity including pooled resize space |
| `pool.gpu_backed_bytes` and `pool.host_backed_bytes` | Current allocations, including reusable pages |
| `pool.host_mapped_pages` | Host pages currently assigned to chats |

## Radeon checks

On the RX 9070 XT, the [portable test](../../src/qwen4/generate/continuous/gpu_tests.rs) compared isolated GPU-only Qwen4-35B-A3B Q2_K generation to two continuously batched INT8 chats. The 3,073-token shared context rounded up to 49 pages. A 32 MiB host budget left 19 GPU pages (1,216 positions). The 2,108-token prompt exceeded that threshold. With a second 35-token prompt the test used 16 host pages, with 21,012,480 bytes on the GPU side and 17,694,720 host-visible bytes. Both 16-token outputs matched the isolated references exactly over 14 shared steps. Both allocations returned to zero after completion.

The [sparse reference test](../../src/qwen4/qsa_tests.rs) checked FP32, FP16 and INT8 with a split at 2,048 positions in a 4,163-position fixture. A separate GPU-only regression covered 33,011 positions. The forced split tests verify addressing and reuse on this adapter. They do not measure the largest feasible context or establish a throughput gain.

A separate release console test used an 8,192-token INT8 pool, 129 MiB host allowance and DFlash 2. That deliberately left only six GPU pages (384 positions). Eight active requests and two queued requests exercised draft batching, cancellation and slot reuse. Ten host pages were in use at the sampled step. The replacement returned `42` while seven peers continued. All backing was released after the queue drained. A subsequent 2,267-token prompt retrieved `583`. Its follow-up reused 2,270 tokens, processed 21 new tokens and returned `583` again.

```powershell
cargo test --offline --locked --lib
cargo test --release --offline --locked --lib -- --ignored --nocapture --test-threads=1 sparse_attention_host_tail continuous_portable_host_kv
```

The second command needs the local Qwen4 checkpoint and a compatible Vulkan device. Unload other model processes first.
