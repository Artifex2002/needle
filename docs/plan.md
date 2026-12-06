# M* on Needle + DIAMOND — Build Plan

## Where we are

- **Done — Needle hw1–hw4** (`needle_implementation/python/needle/`): autograd, NDArray CPU/CUDA backend, ops incl. conv/flip/pad/dilate, `nn` (Linear, Conv, BatchNorm, LayerNorm, RNN, LSTM, Embedding), optimizers, CIFAR/PTB data.
- **Done — Stage 1** (Varun, `ff0e708`): `Request`, `TensorBundle`, `Model`, `Component`, device/inference helpers, `ComponentStore`.
- **Done — Stage 2** (Ashutosh, `b9dab1b`): `Graph`/`Walk`/`Sequential`/`Parallel`/`Loop`, request-local `ExecutionCursor`, `SerialExecutor`. See `docs/stage2_graphs.md`.
- **Verified:** `tests/runtime` (58 tests) passes on both `NEEDLE_BACKEND=np` and `nd`; `apps/stage2_graphs.py` shows all four Stage 2 patterns.
- **Done — Stage 3** (Akshita, `beb5b15`): `Engine`, runtime-owned `RequestState` / `StateHandle`, lifecycle, bounds. See `needle_implementation/docs/stage3_engine.md` (includes next steps for everyone).
- **Done — Stage 4** (Akshita): `Scheduler` with fair node selection, `batch_key` grouping, row/request caps, admission and refill between rounds, padding/masks, device-native concat/split, per-round traces. See `needle_implementation/docs/stage4_scheduler.md`.
- **Done — Stage 5** (Akshita): model registry, YAML/JSON deployment config, `Server` (`submit` / `poll` / `result` / `cancel`, background mode, bounded request-tagged events incl. streamed partials), three generality demos. See `needle_implementation/docs/stage5_serving.md`.
- **Started — Track C tooling** (Varun): validation + benchmark harness in `needle_implementation/python/needle/harness/`, see `needle_implementation/docs/track_c_harness.md`. Verified on a toy model, the Stage 5 demos and the DIAMOND rollout spec (Stage 8 CPU campaign: see the DIAMOND evidence below); GPU benchmark timing is disabled and Stage 9 numbers are pending.
- **Started — Stage 6 preparation** (Ashutosh): A0 reference pin, executed-path inventory, plain-array weight export, and reproducible CPU fixtures are complete; see [DIAMOND guide](diamond/README.md). The covered A1 CPU numerical audit and A2 observation-denoiser assembly/load are complete; first full raw calls pass CPU reference tolerances at batches 1/2 and the early one-node graph matches standalone. See [A2 report](diamond/a2_model.md). A3 full-frame/rollout is implemented with strict checkpoint parity still open; see [A3 report](diamond/a3_sampling.md). Stage 7 full loops and the real-model harness spec now pass initial CPU gates; see [runtime evidence](diamond/stage7_runtime.md). The covered Stage 8 pinned-checkpoint CPU campaign now passes 18/18 checks on both backends; see [validation evidence](diamond/stage8_validation.md). A4 performance work, higher concurrency/hardware coverage and Stage 9 remain pending.

### Known gaps carried forward
- User-run Colab T4 functional CUDA correctness is reviewed; see [evidence and runner correction](diamond/cuda_t4_review.md). Native GPU timing/memory accounting and performance claims remain gated.
- `concat_rows` / `split_rows` are now device-native (Stage 4); the compiled-backend import issue from the hw4 push is fixed.
- **Open (batch failures):** in scheduler mode, one failing request can fail its whole batch. Not yet decided: accept this or isolate failures. See finding 3 in `needle_implementation/docs/track_c_harness.md`.
- `Engine.cancel()` crash on some pending requests with ndarray inputs: fixed in `a7e2bf4`. This changed Stage 3 code (`runtime/engine.py`) and has not had a separate review.

## Who does what

| Person | Track | Stages |
|---|---|---|
| **Ashutosh** | Track A: DIAMOND in Needle, then DIAMOND through the runtime | 6, 7 |
| **Akshita** | Track B: engine, batching/scheduling, serving | 3 ✅, 4, 5 |
| **Varun** | Track C: validation and benchmarks | 8, 9 (tooling starts now) |

Every stage has one owner; others review. All three tracks run **in parallel**. The biggest risk is that the real model needs operators Needle doesn't have, and we only find out after the runtime is built. Ashutosh's track exists to surface that early.

---

## Track A — DIAMOND in Needle (Ashutosh)

Implementation rule: model/runtime code uses our own Needle and code written from scratch. External ML frameworks are restricted to separate reference validation, fixture/checkpoint export, and benchmark tooling; see [AGENTS.md](../AGENTS.md).

A0 is complete for the synthetic CPU denoiser/observation-rollout reference: pinned source/checkpoint/config, strict checkpoint decoding, executed-path inventory, weight mappings, and reproducible fixtures. See [DIAMOND reference and next steps](diamond/README.md), [artifact lock](diamond/reference.lock.json), and [operator audit](diamond/operator_audit.md). Covered Needle numerical acceptance and T4 functional CUDA correctness are now documented in [current progress](diamond/progress.md); strict free-rollout equality remains failing.

### A0. Pin the reference and build an inventory from the model actually running

1. Pin one commit of `eloialonso/diamond` and one Atari checkpoint/config pair.
2. Write a PyTorch script that runs one denoiser call and one full 3-step frame with forward hooks on every module. It records:
   - every module type and `torch.*` / `F.*` call that actually runs;
   - every checkpoint key with its shape and whether it's a parameter or a buffer (e.g. Fourier weights).
3. In the same run, save **fixtures**: inputs, actions, noise, per-block outputs, one denoising step, one full frame, a short rollout.

**Exit:** `inventory.md` and `fixtures/` checked into the repo. Every item in the inventory is a row in the audit table below.

### A1. Operator audit and missing ops

**CPU numerical gate passed for covered pinned-DIAMOND paths:** GroupNorm/AdaGroupNorm, SiLU, sin/cos, differentiable concat, nearest upsample, clamp/floor/uint8-grid quantization, existing convolution/embedding/conditioning, middle attention, and EDM coefficients. See [normalization](diamond/a1_normalization.md), [trig/concat](diamond/a1_trig_concat.md), [image-op validation](diamond/a1_image.md), and [overall progress](diamond/progress.md). See [existing-operator audit and fixes](diamond/a1_existing_ops.md). A2 model assembly/loading and the first-call graph checkpoint are now implemented; see [A2 evidence](diamond/a2_model.md). The DIAMOND action embedding now stays on-device; the generic legacy embedding is unchanged. A4 native-batched-kernel work and CUDA timing/performance validation remain open; covered T4 functional correctness is reviewed.

Starting draft based on DIAMOND's `blocks.py` / `denoiser.py` / `diffusion_sampler.py` vs. our hw4 Needle. **A0's inventory overrides this table.**

| DIAMOND needs | Needle status |
|---|---|
| Conv 3×3, Conv 1×1, stride-2 downsample conv | ✅ exists. Weights need a layout change from PyTorch `(O,I,k,k)` to needle `(k,k,I,O)`. |
| GroupNorm, adaptive GroupNorm (scale/shift from a linear on the conditioning vector) | ✅ implemented in Needle; CPU forward/backward reference checks pass. DIAMOND block integration pending. |
| SiLU | ✅ stable Needle composition; CPU forward/backward and extreme-input checks pass. |
| Fourier noise features (fixed random buffer → `cat(cos, sin)`) | ✅ sin/cos/concat implemented; CPU output/input-gradient checks use actual saved Fourier buffer. Model layer integration pending. |
| Action embedding over the past frames, flattened | ✅ `Embedding` |
| Conditioning projection (Linear → SiLU → Linear) | ✅ after SiLU |
| Concat along channels (frame stacking, U-Net skips) | ✅ differentiable `ops.concatenate`; CPU variable-size forward/backward checks pass. |
| Nearest-neighbor 2× upsampling | ✅ Needle integer nearest upsample; CPU forward/backward and second derivatives verified. |
| Self-attention (always present in the U-Net middle blocks) | ✅ CPU saved-weight attention values/gradients verified with existing Needle matmul/softmax. Native batched kernel remains A4; current matmul loops in Python. |
| EDM scalings `c_in`, `c_skip`, `c_out`, `c_noise = log(σ)/4` | ✅ scalar tensor math |
| Clamp → uint8 round trip (×255, truncate, ÷255) | ✅ clamp/floor and detached float32 quantization implemented; CPU codes and outputs match original wrapper at bin boundaries. |
| Karras sigma schedule, Euler update (churn = 0) | ✅ NumPy + tensor math |

Each new op gets forward + backward + a PyTorch parity test, written the same way as the hw4 tests.

**Exit:** every inventory row is ✅ with a passing parity test and a weight-mapping rule.

### A2. Blocks and U-Net

**Implemented for the pinned Atari observation denoiser:** own Needle blocks/U-Net, strict loading of all 235 parameters and the Fourier buffer, device-resident action embedding, CPU first-call parity at batches 1/2, and bit-identical standalone versus one-node graph execution. Per-block gates distinguish measured reference float32 roundoff from exact comparison; one batch-1 quantized pixel differs by one bin. See [A2 report](diamond/a2_model.md).

1. Implement blocks: residual block with adaptive GroupNorm, attention block, down/upsample, Fourier features, action embedding, conditioning projection.
2. Assemble the conditional U-Net and the denoiser wrapper (EDM scalings, clamp, quantization).
3. Write the checkpoint → Needle weight loader (layout conversions, buffers).

**Exit:** per-block outputs match the fixtures within documented tolerances.

### A3. Early go/no-go checkpoints (report to the team as each lands)

**Reached:** first complete denoiser call at batches 1/2 within the original raw-output tolerance, and the early Component/SerialExecutor checkpoint. **Implemented:** a full three-step Euler frame and short supplied-action rollout, with independent control-oracle tests. **Open:** strict checkpoint rollout parity; all three CPU runs have 1/3/5 one-bin pixel differences across the frames. See [A3 diagnostics](diamond/a3_sampling.md) and the [identical-input precision diagnosis](diamond/a3_precision.md). Initial numerical divergence is isolated; strict failures remain visible. Full runtime loops and a real-model harness spec are now implemented with initial CPU parity; see [Stage 7 evidence](diamond/stage7_runtime.md). The covered pinned-checkpoint CPU validation campaign now passes; see [Stage 8 evidence](diamond/stage8_validation.md). CPU benchmark accounting/timing fixes and the initial four-mode pilot are complete; see [pilot results](diamond/cpu_benchmark_pilot.md). No consistent CPU throughput gain was observed. Profiling, workload/load sweeps, ablations and CUDA validation remain next. See [benchmark prerequisites](diamond/benchmark_readiness.md). No performance claim.

| Checkpoint | What it proves |
|---|---|
| One denoiser call matches the fixture | The model is feasible in Needle |
| Same call at batch sizes 1 and 2 matches | Batching is correct on our real workload |
| One frame from a handwritten Euler sampler | The full numerical path works |
| Short rollout with supplied actions | Frame/action history handling is right |
| Serial vs. batched timing | There is a real batching speedup to chase |

### A4. Performance groundwork

**Latest experiment:** shape-level CPU profiling, a rejected slower tiled-matmul candidate, and arrival/burst tests at concurrency/batch cap four are recorded with PNG/SVG plots. Production retains the proven copy optimization. See [evidence](diamond/tiled_matmul_and_arrivals.md) and [remaining gates](diamond/remaining_work.md).

**CPU progress:** profiling found compaction dominant; contiguous-run copying now passes bit-level tests and improves paired end-to-end throughput by 1.54× handwritten / 1.51× continuous on Apple M3. This is a shared backend gain, not a scheduling win. First mixed-budget ablations are measured. See [evidence and remaining work](diamond/cpu_compaction.md).

- Replace the Python-loop batched matmul with a real kernel (CPU and CUDA).
- Profile one U-Net forward on a Colab GPU and fix the worst hotspot (likely conv im2col or attention).

**Track A exit (= Stage 6 exit):** standalone Needle DIAMOND matches the reference fixtures for one step, one frame and a short rollout.

---

## Track B — General runtime (Akshita)

The model declares computation and state; the runtime manages execution, batching and request lifetimes. No DIAMOND-specific logic goes in the runtime. Stages 1–3 are done; Akshita owns 4 and 5.

### Stage 4 work list (Akshita)
- Scheduler in `runtime/scheduler.py` driving `Engine.admit()` / `ready_tasks()` / `execute()`; the engine stays policy-free.
- Ready queues by node and `batch_key`; fair selection; `max_batch_rows` caps; refill freed capacity each round.
- Native Needle concat/split to replace the NumPy `concat_rows` / `split_rows`.
- Tracing hooks (queue wait, chosen group, batch membership, execution time) **in the format Varun's benchmark harness consumes** — agree the format with him first.
- Stage 3 follow-up: release cursor intermediates after their last consumer within a Walk (currently held until the Walk ends).

### Stage 5 work list (Akshita)
- Serving layer over the engine: `submit` / `poll` / `result` / `cancel`, bounded output events from `on_event`.
- Registry, config YAML, the three generality demos.

## Track C — Validation and benchmarks (Varun), starting now
Varun does not wait for DIAMOND. He builds the tooling against the existing engine and toy models, then reruns it on DIAMOND.

1. **Validation harness (Stage 8 groundwork):** reusable checks that take any `Model`: batched = isolated, batch-row reordering preserves results, mixed loop limits and arrival times, cancellation/failure cleanup, no retained autograd history, bounded memory over long runs. Run it against Stage 3 now; it becomes the Stage 4 and Stage 7 acceptance gate.
2. **Benchmark harness (Stage 9 groundwork):** workload generator (equal, staggered, mixed horizons, mixed loop budgets, bursts), metric collection (p50/p95 latency incl. admission wait, time to first output, outputs/s, requests/s, evals/s, batch occupancy, queue wait, scheduling overhead, peak memory), warmup and device-sync handling, result/trace saving.
3. **Baselines:** handwritten serial Needle, serial graph executor (`SerialExecutor`), fixed-cohort batched Needle. The continuously batched baseline arrives with Akshita's Stage 4.
4. **CUDA check on Colab GPU:** build the CUDA backend and run `tests/hw4` and `tests/runtime` with `NEEDLE_BACKEND=nd` on GPU. The dedicated framework-free CUDA/Diamond campaign now supplies [reviewed T4 evidence](diamond/cuda_t4_review.md).

### Integration points
| When | Who | Check |
|---|---|---|
| Stage 4 lands | Akshita → Varun | Validation harness passes on the scheduler; continuous-batching baseline added |
| Stage 6 exit | Ashutosh → Varun | Harness and baselines run on the real denoiser |
| Stage 7 exit | Ashutosh → Varun | Full Stage 8 gate on DIAMOND, then Stage 9 |

### Stage 1 — Model and component interfaces ✅ done (Varun)
- Request: request ID, model ID, input parts, requested outputs, generation settings.
- Named tensor bundles, kept separate from scalar/control metadata.
- Model interface: input processing, graph declaration, Walk selection, state declaration, component creation, output postprocessing.
- Component interface: input prep, batch compatibility, collate, forward, split.
- Device/dtype handling on the existing Needle backend; inference without autograd history.
- Config separate from weight loading; loaded weights shared across requests.

**Exit:** two small Needle components with different inputs run through the same interface.

### Stage 2 — Graph and Walk interpreter ✅ done (Ashutosh)
- Nodes and named edges; sequential composition; parallel branches and joins.
- Named loops, loop-carried tensors, nested loops, per-request limits and early stop.
- Named Walks, request-specific Walk sequences, output rebinding between Walks.
- Graph definition kept separate from each request's execution cursor.
- Validation: missing inputs, unknown nodes, bad bindings, loop bounds.

**Exit:** small deterministic graphs show sequential, branch/join, multi-Walk and nested-loop patterns without changing interpreter code.

### Stage 3 — Engine, state ownership, request lifecycle ✅ done (Akshita)
- One engine dispatching components and routing outputs.
- State categories: shared weights, persistent request state, edge intermediates, scratch.
- Lifecycle: declare → admit → prepare → forward → commit; state advances only after success.
- Retry on delayed admission; completion, failure, cancellation at safe points.
- Free tensors after their last consumer; bound active/pending requests and retained outputs.

**Exit:** interleaved stateful requests match isolated runs; long runs stay bounded in memory.

### Stage 4 — Batching and continuous scheduling ✅ done (Akshita)
- Ready queues by component and compatibility; components declare who can share a forward.
- Collate → one batched Needle forward → split, with stable row-to-request mapping.
- Adapters define stacking/padding/masks; batch and resource limits; fair queue selection.
- Admit arrivals between steps, refill freed capacity, apply backpressure, trace everything.

**Exit:** requests on different paths and iterations batch when compatible and finish independently.

### Stage 5 — Config, serving interface, generality check ✅ done (Akshita)
- Model registry and config lookup; `submit` / `poll` / `cancel`; bounded output events.
- Config: checkpoint, device/dtype, batch limits, capacity; single-device placement.
- Three demos: (1) image + tokens → two encoders → fusion, (2) encode → stateful iterative decoder, (3) outer loop with inner refinement.

**Exit:** all three demos run without editing the engine, interpreter or scheduler.

### Sync point with Track A
As soon as Ashutosh reproduces one denoiser call (A3, first row), wrap it as a `Component` and run it through a minimal graph with `SerialExecutor`. If the interface doesn't fit the real model, fix it **before** Stage 4 is built on top of it.

---

## Later stages

### Stage 7 — Integrate DIAMOND through the runtime (Ashutosh)

**Implemented; initial CPU gate passed:** full nested graph loops with explicit history edges, per-row schedules and frame streams. Pinned Breakout serial graph and scheduler match standalone exactly on native/NumPy CPU; the real-model harness spec passes on a small denoiser. Broader Stage 8 and independent reference numerical gates remain open. See [evidence](diamond/stage7_runtime.md).

```
Loop("rollout", cap="horizon", body=Sequential([
    InitFrameNoise(),
    Loop("denoise", cap="denoise_steps", body=DenoiseStep()),
    CommitHistory(),
    EmitFrame(),
]))
```
(Conceptual, not an existing API.)

- Carry the noisy frame across denoise steps; keep histories fixed within a frame.
- Fresh noise and a reset inner loop per frame; update histories at the frame boundary.
- Horizon and denoise budgets via generic loop limits.
- Batch identical steps first, then mixed steps using each row's own `sigma` / `next_sigma`.
- DIAMOND equations stay inside its adapter.

**Exit:** DIAMOND runs by adding model/component/config code only.

### Stage 8 — Validate integrated execution (Varun)

**Covered CPU gate passed:** pinned Breakout passes all 18 generic checks on native and NumPy CPU with exact comparisons and real batches of two. Failure cleanup follows the existing batch-level policy. Memory checks cover Tensor counts across two waves, not native/device bytes. See [results and remaining limits](diamond/stage8_validation.md).
- Handwritten Needle = serial executor (same actions/noise).
- Batched = separate runs; batch-row order doesn't change results.
- Mixed horizons, denoise budgets and arrival times; mixed-step batches use the right sigmas.
- No dropped or duplicated frames; cancellation/failure clean up; scratch reuse can't corrupt outputs.
- No autograd history retained in long runs; Stage 5 demos still pass.

### Stage 9 — Benchmarks (Varun)

**Initial CPU pilot complete:** exact work/results across all four modes on clean revision `9344032`, three alternating repeats, four requests and concurrency/batch cap two. No consistent throughput improvement; batched latency is higher. See [numbers and limits](diamond/cpu_benchmark_pilot.md). Follow-up profiles and a bit-preserving CPU compaction change show a shared backend gain, with initial mixed-budget ablations near parity; see [controlled A/B](diamond/cpu_compaction.md). Next profile tiled matmul/layout conversion and expand workload/load coverage; GPU work requires a user-run Colab notebook.

Baselines: handwritten serial Needle → serial graph executor → fixed-cohort batched → continuously batched (→ optional handwritten continuous scheduler).

- Hold model, checkpoint, backend, dtype, actions/noise and work constant.
- Workloads: equal-length, staggered, mixed horizons, mixed denoise budgets, bursts; sweep load and batch limits.
- Metrics: p50/p95 latency (including admission wait), time to first frame, frames/s, requests/s, denoiser evals/s, batch occupancy, queue wait, scheduling overhead, peak memory.
- Ablate batching, continuous refill and mixed-step batching separately. Keep DIAMOND's default 3-step sampler visible in results.
- Save commands, configs, raw results and traces.

---

## Out of scope for now
Paged KV, prefix caching, offloading, distributed execution, advanced streaming, Metal backend work. The core interfaces should leave room for them.
