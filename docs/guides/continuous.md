# Qwen4 continuous batching

[Documentation](../README.md) · [Serving settings](serving.md) · [Context sizing](context.md) · [Elastic serving](elastic-serving.md)

Use this mode when independent chats often overlap. The native console supports up to eight simultaneous requests and a FIFO queue of up to 16 more. The default remains `--max-running 1`, which uses two resident chat states and runs them one at a time.

```powershell
pnpm --dir web build
cargo run --release --locked -- console --native --max-running auto --context auto --kv-cache f16 --start-unloaded
```

Use the existing Q2_K shards. Open the [local console](http://127.0.0.1:8742/chat), load the model and start a long answer in Chat A. Switch to Chat B and send another prompt. With more than two slots, use the conversation selector to switch between chats A through H. **Requests** shows active and queued jobs, each with an independent Stop action. **Slots** shows each physical slot's usage. A conversation can move to a different physical slot after eviction.

## Choosing concurrency

- **Auto** (`--max-running auto`) plans the context first, then adds slots while the estimated memory use fits the available budget, including the reserve and padding. It includes private buffers, page tables, full attention capacity, growth workspace, scratch, weights and a minimum expert cache. It cannot select more slots than there are pages. Without memory telemetry it uses one paged slot. The slot count is fixed until reload. Live occupancy changes as requests arrive.
- **2 through 8** request a fixed number of slots subject to device and memory checks. The context is one shared token budget. Actual concurrency depends on how many reservations fit. Choose a smaller limit to leave more space for experts or speculative rows.
- **1** selects sequential execution with two separate chat histories and fixed KV storage.
- `--slots` sizes the expert cache independently. When it is automatic, the cache allocator measures memory after the private state has been materialized and allows for future growth of the shared attention buffers.

## Pool and scheduling rules

- The [context planner](context.md) uses model metadata, adapter limits, KV precision and available memory. A fixed count is also supported. The scheduler never checks the GPU name. Standard WGSL works without cooperative matrices, FP16 arithmetic, GPU routing banks or DFlash.
- Each request reserves enough 64-token pages for the templated prompt, history and maximum answer. Each slot has its own page table. A single request can take all the pages. When the head request cannot fit alongside an active one it waits. A request that exceeds the entire context fails individually. Reducing an unnecessarily large maximum answer can improve concurrency.
- Target KV and sparse index keys grow together when a row first needs a new page. One page across ten attention layers costs 778,240 bytes with INT4, 1,105,920 bytes with [INT8 KV](elastic-serving.md#kv-storage), 1,720,320 bytes with FP16 or 3,031,040 bytes with FP32. Sparse index keys stay FP32. The arena grows geometrically up to the configured capacity. wgpu storage buffers have a fixed size, so growth copies one layer at a time. The memory planner allows an extra layer during a copy. This can add latency at growth boundaries.
- A completed cacheable chat retains the exact processed prefix. Cancellation, rejected draft tails and shorter replies return unused pages to the pool. When space is tight the scheduler evicts the least recently used idle prefixes until the request fits. Active reservations are protected. Partial pages cannot be shared. The allocation stays at its high-water mark while any chat holds pages. After the last reservation is released, the engine drops the backing buffers. The driver may cache that memory.
- Weights, packed expert slots, projection scratch and the attention arena are shared. Recurrent matrices, convolution history, verification journals and optional DFlash rings are allocated privately for each planned slot. [Host KV](host-kv.md) optionally extends the pool with host-visible pages. The allocator uses free GPU pages first and grows each tier independently. [KV migration](kv-migration.md) can swap frequently read host pages with less active GPU pages between steps. Prefixes remain private by default. With `--share-prefixes`, compatible named chats can copy a complete idle checkpoint into their own pages.
- During startup a tick can run one prompt chunk per slot. Once any slot is decoding, the scheduler rotates through pending prompts and processes at most one chunk before the next target pass. With multiple active requests, a chunk is at most 128 rows. Requests ready at the start of the tick share a target decode pass. Projections, attention and expert scheduling process the combined rows. Recurrent work uses disjoint segments with separate histories. Each slot commits only its own verified prefix. Cancellation takes effect at a tick boundary.
- The combined target window defaults to eight rows and can grow to 32. Fresh DFlash proposals can share a five-layer forward pass and a single readback. A single request can use at most eight rows. The continuous path does not record future command buffers because slot ownership and page bindings may change between steps.
- Profiled requests and CPU expert offload run exclusively. Different expert kernels or eviction policies and overlapping requests for the same cached session wait their turn. The queue preserves arrival order, so a blocked head can delay later requests.

## Dynamic verification

The scheduler reserves one anchor row for each ready request. Spare rows rotate among the active physical slots. The scheduler skips new proposals when a slot gets only an anchor and redistributes unused verification rows after proposals. It accounts for confidence trimming, stop tokens, Auto calibration and remaining output limits. With the default eight rows, two full proposals receive four rows each. If one slot needs only an anchor, its peer can get seven rows. With eight ready requests all eight rows go to anchors. Every ready slot advances on each pass, including when another slot has just been cancelled.

For example, a fresh DFlash block proposes seven guesses. Four target rows check the anchor and three guesses and produce four predictions. If all four predictions match the first four guesses, prediction four becomes the next anchor and the remaining three guesses can be verified on the next pass. This saves a DFlash call. If any prediction differs, even the last one, the scheduler discards the suffix. The suffix holds only token IDs. Cancelling or replacing a request drops it.

All participating slots commit their recurrent updates in one submission using independent lengths. Greedy, multi-row and multi-wave GPU routing use the same top-eight probability calculation. The [hardware comparison](../../src/qwen/generate/continuous/gpu_tests.rs) checks every generated ID and stop decision against isolated greedy decoding.

## Batched DFlash

Under **Load model → DFlash requests**, choose **Batch ready chats** (default) or **Draft separately**. The second option keeps continuous target batching enabled. Use `--serial-drafts` with a native continuous DFlash console to start in that mode. Rust callers can use `Engine::set_draft_batching(false)` on a continuous engine.

When two or more chats need fresh neural drafts in the same tick, the scheduler groups them automatically up to the device's scratch capacity. Greedy turns, paused drafters and requests with a reusable suffix do not launch fresh blocks. If scratch is small, the scheduler splits the requests into smaller groups or uses single calls. No wait is added to collect extra requests.

Each participating chat contributes eight draft positions, independently of the target row limit. The dense projections and convolutions run across the combined rows. Convolution history restarts at each block boundary. Rotary position encoding and attention use each chat's private KV ring. The default output projection visits each block separately with its own full or reduced vocabulary. [DFlash scoring](../../src/qwen/draft/scoring.rs) can pair compatible heads and move candidate selection onto the GPU. All blocks share one readback. See the [Basalt comparison](basalt-comparison.md).

## Wider verification

Choose **Load model → Target rows per step** or use `--target-rows 16` with `console --native --max-running auto`. Choose Auto (eight or 16) or a fixed limit from 8 to 32. The default is eight. With DFlash enabled, select a nonzero draft length in Chat settings to use the additional rows. Prompt lookup can also use them. Greedy requests require only one row each.

| Chats generating together | Rows each at 8 total | At 16 | At 24 | At 32 |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 4 | 8 | 8 | 8 |
| 4 | 2 | 4 | 6 | 8 |
| 8 | 1 | 2 | 3 | 4 |

The table assumes equal demand and enough proposed tokens. Each sequence has one anchor and at most seven guesses. The draft checkpoint, verification journal and draft KV ring keep their per-sequence dimensions. The scheduler changes only the shared target window. For example, at eight active chats a 16-row step can check one guess per chat. No additional sequence capacity is implied.

The [direct expert router](../../src/qwen/kernels/route.wgsl) can schedule up to 256 assignments for a wide pass. Layers with less cache space use the [multi-wave planner](../../src/qwen/kernels/prompt_route.wgsl) and preserve decode weighting and eviction rules. The host handles smaller or CPU-routed configurations. The short-window kernels split large packed Q8 and hyperconnection projections into groups of eight rows. Partial maxima, token IDs and routing feedback use separate scratch ranges.

A multi-slot engine reserves room for 32 logit rows when the adapter's storage binding can hold the token and logit workspaces. At equal prefill size this adds about 22.73 MiB of GPU scratch and 22.73 MiB of readback capacity. A small binding can reduce the prefill chunk size or cap verification at 24, 16 or eight rows. The Rust API exposes `Engine::set_target_rows` and checks the resolved capacity. The console clamps a requested limit to the available capacity.

### How Auto chooses a row limit

Use `--target-rows auto` or call `Engine::set_target_policy(TargetRows::Auto)` on a continuous engine. The [controller](../../src/qwen/target_rows.rs) measures the cost of advancing the active chats together. This is separate from automatic slot sizing at model load and from each chat's draft length and confidence checks.

1. Start at eight rows. Stay there if the adapter cannot support 16, fewer than two chats are ready, or all requests fit in eight rows. Every ready chat keeps an anchor row.
2. Measure as many passes as there are ready chats. If at least 80% of checked guesses matched, try 16 rows. With eight ready chats the baseline has no guesses to score, so try 16 directly after measuring. Start a trial only when each ready chat has at least 16 output tokens left in its budget.
3. Measure two to four passes at the wider limit. After two passes, Auto can stop a probe early if expert fill bytes per committed token increased and measured time per committed token regressed by over 4%. Keep it only if some pass used more than eight rows, at least 65% of guesses matched and the measured cost fell by more than 2%. A match rate below 55% can end a trial after two steps.
4. Continue measuring. Return to eight if the cost reaches 104% of the baseline, acceptance drops below 65% or no pass in the block uses extra rows. Wait 48 eligible passes before recalibrating after a loss. After 32 sustained wide passes, measure a fresh baseline.

Each block's cost is elapsed decode time divided by the sum of anchors and accepted guesses. It covers scheduling, drafting, target evaluation, readback and submitting state updates. No extra GPU synchronization is required. Changes to ready slots, draft eligibility or request identity start a new measurement. A completed trial remains visible under **Slots → Adaptive verification** until replaced or unloaded.

## API and counters

When unloaded, send `POST /api/model` with `{"load":true,"context":8192,"max_running":"auto","target_rows":"auto"}`. An integer from 1 through 8 also works for `max_running`. For a fixed row limit, use an integer from 8 through 32 in continuous mode. With DFlash enabled in continuous mode, add `"batch_drafts":false` for separate draft calls. Omit `target_rows` and `batch_drafts` for sequential mode. Omitted settings retain their previous selections. The **Load model** dialog offers the same choices.

`native.supports_auto_rows` indicates support for automatic row selection. `native.target_rows` records the requested policy as a number or `"auto"`. `native.automatic_running` records whether concurrency is automatic. `native.max_running` reports the resolved count (zero while Auto is unloaded). `native.context_plan.private_bytes_per_slot` includes recurrent state, verification journals and optional draft rings. `native.extra_session_bytes` counts the combined private buffers beyond the first slot.

Submit a separate `POST /api/runs` for each conversation. Supply full message history and distinct `session_id` values for prefix reuse. The returned ID identifies active and queued jobs. `POST /api/cancel` accepts the same ID. A full queue returns HTTP 429.

`GET /api/state` exposes the first two running jobs as `active` and `secondary`, subsequent jobs in `additional`, then `waiting`, `history` and each run's physical `slot`. The active list can reorder after completion. Track the request ID. `native.pool` includes these counters.

| Counter | Meaning |
| --- | --- |
| `capacity_pages` | Maximum shared capacity after page rounding |
| `reserved_pages` | Per-slot admission budgets, including retained idle prefixes |
| `mapped_pages` | Per-slot pages holding live rows |
| `backed_pages`, `backed_bytes` | Current attention allocation, including internal free space and sparse keys |
| `migration` | [Page moves, bytes and estimated GPU read share](kv-migration.md#monitoring) when automatic migration is active, otherwise `null` |
| `peak_pages`, `reclaimed_pages` | Peak allocation and cumulative returns since model load |
| `shared_steps`, `shared_rows` | Combined target passes and total rows, including rejected draft positions |
| `draft_head_pairs` | Pairs of draft blocks that shared vocabulary projection and top-16 reduction |
| `draft_readback_bytes` | Draft payload returned to the CPU, including unpaired blocks |
| `draft_batches`, `batched_drafts` | Number of multi-chat DFlash submissions and the logical calls they contain. Subtract submissions from calls to get the readbacks saved. |
| `target_rows`, `target_capacity` | Active row limit and maximum supported by the allocated workspace |
| `adaptive_rows` | Auto only. Phase, ready chats, current timing samples, probes, promotions and fallbacks |
| `adaptive_rows.last_trial` | Most recent completed comparison, including both costs in ms per token, acceptance and whether 16 rows were kept |
| `peak_rows`, `wide_steps` | Largest shared pass and count of shared passes with more than eight rows since load |

A run's `native.shared_steps` counts its participation. A shared expert fill is charged to the first row that used it. Per-request decode rates include waiting for other requests after the first prediction. The live chart sums those rates. To measure aggregate throughput, divide total output tokens by elapsed wall time for the whole batch.

In **Requests**, inspect the run's draft and verification counters.

| Run field | Meaning |
| --- | --- |
| `native.draft_calls` | Fresh DFlash blocks requested by this chat, including batched blocks |
| `native.batched_draft_calls` | Blocks from this chat included in a multi-chat draft submission |
| `native.draft_ms` | Time attributed to this chat. A shared submission's elapsed time is divided equally among its participants. |
| `native.reused_draft_steps` | Target passes using saved guesses, with no new draft call for that slot |
| `native.reused_draft_tokens` | Saved guesses sent for verification, including any later rejected |
| `native.borrowed_rows` | Rows gained compared with allocating by requested widths before seeing proposals |
| `native.decode_windows` | Per-request row counts grouped by width from one to eight |

The Auto controller counts a pass with reused guesses as a draft batch. The bonus prediction never counts as an additional accepted draft token.

## Reproducing the tests

Run each test in a fresh process with other model servers unloaded. The first six tests require the local DFlash checkpoint and cooperative matrices. The next three use only the target checkpoint. The router test needs a Vulkan adapter.

```powershell
cargo test --release --locked --lib batched_dflash -- --ignored --nocapture --test-threads=1
cargo test --release --locked --lib adaptive_verification -- --ignored --nocapture --test-threads=1
cargo test --release --locked --lib wide_verification -- --ignored --nocapture --test-threads=1
cargo test --release --locked --lib concurrency_sweep -- --ignored --nocapture --test-threads=1
cargo test --release --locked --lib continuous_gpu -- --ignored --nocapture --test-threads=1
cargo test --release --locked --lib continuous_windows -- --ignored --nocapture --test-threads=1
cargo test --release --locked --lib continuous_portable -- --ignored --nocapture --test-threads=1
cargo test --release --locked --lib portable_slot_pressure -- --ignored --nocapture --test-threads=1
cargo test --release --locked --lib wide_prompt_lookup -- --ignored --nocapture --test-threads=1
cargo test --release --locked --lib gpu_window_matches_cpu_cache_and_weights -- --ignored --nocapture --test-threads=1
```

[Summarize target rows](../../tools/summarize_target_rows.py) reads the saved JSONL or a UTF-8 log from one successful `adaptive_verification` run with both output streams captured. It checks for complete, matched groups and excludes trial zero when calculating medians. Use one file per adapter.

```powershell
python tools/summarize_target_rows.py artifacts/results/adaptive-rows.jsonl
```

See the [scheduler](../../src/qwen/generate/continuous.rs), [allocator](../../src/qwen/pages.rs) and [test workloads](../../src/qwen/generate/continuous/gpu_tests.rs).
