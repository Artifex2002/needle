# M* on Needle + DIAMOND — Build Plan

## Where we are

- **Done — Needle hw1–hw4** (`needle_implementation/python/needle/`): autograd, NDArray CPU/CUDA backend, ops incl. conv/flip/pad/dilate, `nn` (Linear, Conv, BatchNorm, LayerNorm, RNN, LSTM, Embedding), optimizers, CIFAR/PTB data.
- **Done — Stage 1** (Varun, `ff0e708`): `Request`, `TensorBundle`, `Model`, `Component`, device/inference helpers, `ComponentStore`.
- **Done — Stage 2** (Ashutosh, `b9dab1b`): `Graph`/`Walk`/`Sequential`/`Parallel`/`Loop`, request-local `ExecutionCursor`, `SerialExecutor`. See `docs/stage2_graphs.md`.
- **Verified:** `tests/runtime` (58 tests) passes on both `NEEDLE_BACKEND=np` and `nd`; `apps/stage2_graphs.py` shows all four Stage 2 patterns.
- **Done — Stage 3** (Akshita, `beb5b15`): `Engine`, runtime-owned `RequestState` / `StateHandle`, lifecycle, bounds. See `needle_implementation/docs/stage3_engine.md` (includes next steps for Varun and Ashutosh).
- **Not started:** Stages 4–5 (batching, serving) and Stages 6–7 (DIAMOND).

### Known gaps carried forward
- `runtime/device.py` `concat_rows` / `split_rows` round-trip through NumPy (host copies on every batched forward). Replace with a native Needle concat before Stage 9 benchmarks.
- CUDA backend has never been built or tested (no GPU so far). Validate on Colab GPU before any CUDA claims.
- `concat_rows` note above is now Varun's Stage 4 task; the compiled-backend import issue from the hw4 push is fixed.

## Who does what

| Person | Track | Stages |
|---|---|---|
| **Ashutosh** | Track A: DIAMOND components in Needle | 6, then leads 7 |
| **Akshita** | Track B1: engine, state ownership, request lifecycle | 3 |
| **Varun** | Track B2: batching, scheduling, serving | 4, 5 |
| **All three** | Integration, validation, benchmarks | 7, 8, 9 |

All three tracks run **in parallel from day one**. The biggest risk is that the real model needs operators Needle doesn't have, and we only find out after the runtime is built. Ashutosh's track exists to surface that early.

---

## Track A — DIAMOND in Needle (Ashutosh)

### A0. Pin the reference and build an inventory from the model actually running

1. Pin one commit of `eloialonso/diamond` and one Atari checkpoint/config pair.
2. Write a PyTorch script that runs one denoiser call and one full 3-step frame with forward hooks on every module. It records:
   - every module type and `torch.*` / `F.*` call that actually runs;
   - every checkpoint key with its shape and whether it's a parameter or a buffer (e.g. Fourier weights).
3. In the same run, save **fixtures**: inputs, actions, noise, per-block outputs, one denoising step, one full frame, a short rollout.

**Exit:** `inventory.md` and `fixtures/` checked into the repo. Every item in the inventory is a row in the audit table below.

### A1. Operator audit and missing ops

Starting draft based on DIAMOND's `blocks.py` / `denoiser.py` / `diffusion_sampler.py` vs. our hw4 Needle. **A0's inventory overrides this table.**

| DIAMOND needs | Needle status |
|---|---|
| Conv 3×3, Conv 1×1, stride-2 downsample conv | ✅ exists. Weights need a layout change from PyTorch `(O,I,k,k)` to needle `(k,k,I,O)`. |
| GroupNorm, adaptive GroupNorm (scale/shift from a linear on the conditioning vector) | ❌ build. Match the checkpoint's group size and eps. |
| SiLU | ❌ build (`x * sigmoid(x)`) |
| Fourier noise features (fixed random buffer → `cat(cos, sin)`) | ❌ need `sin`, `cos`, concat |
| Action embedding over the past frames, flattened | ✅ `Embedding` |
| Conditioning projection (Linear → SiLU → Linear) | ✅ after SiLU |
| Concat along channels (frame stacking, U-Net skips) | ❌ build |
| Nearest-neighbor 2× upsampling | ❌ build (backward = sum-pool) |
| Self-attention (always present in the U-Net middle blocks) | ❌ needs softmax and a real batched matmul. The current batched matmul loops in Python. |
| EDM scalings `c_in`, `c_skip`, `c_out`, `c_noise = log(σ)/4` | ✅ scalar tensor math |
| Clamp → uint8 round trip (×255, truncate, ÷255) | ❌ need `clamp`, `floor`. This round trip changes the following steps, so it must be reproduced exactly. |
| Karras sigma schedule, Euler update (churn = 0) | ✅ NumPy + tensor math |

Each new op gets forward + backward + a PyTorch parity test, written the same way as the hw4 tests.

**Exit:** every inventory row is ✅ with a passing parity test and a weight-mapping rule.

### A2. Blocks and U-Net

1. Implement blocks: residual block with adaptive GroupNorm, attention block, down/upsample, Fourier features, action embedding, conditioning projection.
2. Assemble the conditional U-Net and the denoiser wrapper (EDM scalings, clamp, quantization).
3. Write the checkpoint → Needle weight loader (layout conversions, buffers).

**Exit:** per-block outputs match the fixtures within documented tolerances.

### A3. Early go/no-go checkpoints (report to the team as each lands)

| Checkpoint | What it proves |
|---|---|
| One denoiser call matches the fixture | The model is feasible in Needle |
| Same call at batch sizes 1 and 2 matches | Batching is correct on our real workload |
| One frame from a handwritten Euler sampler | The full numerical path works |
| Short rollout with supplied actions | Frame/action history handling is right |
| Serial vs. batched timing | There is a real batching speedup to chase |

### A4. Performance groundwork

- Replace the Python-loop batched matmul with a real kernel (CPU and CUDA).
- Profile one U-Net forward on a Colab GPU and fix the worst hotspot (likely conv im2col or attention).

**Track A exit (= Stage 6 exit):** standalone Needle DIAMOND matches the reference fixtures for one step, one frame and a short rollout.

---

## Track B — General runtime (Varun & Akshita)

The model declares computation and state; the runtime manages execution, batching and request lifetimes. No DIAMOND-specific logic goes in the runtime.

### B0. Engine ↔ scheduler contract (Akshita + Varun together, 1 day)

Stages 1–2 already fixed `Component` (`prepare_inputs` / `batch_key` / `can_batch` / `collate` / `forward` / `split_outputs`) and the cursor (`ready()` / `complete()` / `stop_loop()`). The only new interface to agree on is the boundary between Akshita's engine and Varun's scheduler:

- How the engine exposes ready work across all active requests (e.g. `engine.ready_tasks() -> [(request_id, ReadyNode)]`).
- How the scheduler hands back a batched result (e.g. `engine.commit(request_id, token, bundle)` / `engine.fail(request_id, token, error)`).
- State handle API components will use: `declare`, `read`, `write`, `commit`, `release`.
- Request lifecycle events the serving layer listens to: admitted, step done, completed, failed, cancelled.

**Exit:** stub `runtime/engine_api.py` with docstrings merged; both sign off.

### Split of work after B0

| | **Akshita (B1: Stage 3)** | **Varun (B2: Stages 4–5)** |
|---|---|---|
| Stage 3 | **Owns it**: engine dispatch over many cursors, state stores, declare → admit → prepare → forward → commit, retry, cancellation, tensor release, memory bounds | — |
| Stage 4 | Implements the B0 engine hooks the scheduler calls | **Owns it**: ready queues by `batch_key`, multi-request `execute`, row mapping, admission between steps, refill, backpressure, fair selection, tracing; native concat to replace the NumPy `concat_rows` |
| Stage 5 | — | **Owns it**: registry, config YAML, `submit` / `poll` / `cancel`, output events, the three demos |

**How Varun starts now without waiting for Stage 3:** the real `Component`, `ComponentStore` and `ExecutionCursor` already exist. He only needs a **mock engine** implementing the B0 hooks: a dict of cursors with no state store or lifecycle. Batching across cursors, queues, the serving API, registry and config can all be built and tested on it. Akshita's engine replaces the mock when Stage 3 lands.

### Integration points between Akshita and Varun

| When | What gets connected | Check |
|---|---|---|
| Mid Stage 3 | Akshita's engine (no state yet) replaces Varun's mock | Stage 2 patterns run under his scheduler; batched = unbatched |
| End of Stage 3 | State stores and lifecycle wired in | Interleaved stateful requests match isolated runs; memory stays bounded |
| Stage 5 | Full stack behind the serving API | All three demos pass |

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

### Stage 4 — Batching and continuous scheduling
- Ready queues by component and compatibility; components declare who can share a forward.
- Collate → one batched Needle forward → split, with stable row-to-request mapping.
- Adapters define stacking/padding/masks; batch and resource limits; fair queue selection.
- Admit arrivals between steps, refill freed capacity, apply backpressure, trace everything.

**Exit:** requests on different paths and iterations batch when compatible and finish independently.

### Stage 5 — Config, serving interface, generality check
- Model registry and config lookup; `submit` / `poll` / `cancel`; bounded output events.
- Config: checkpoint, device/dtype, batch limits, capacity; single-device placement.
- Three demos: (1) image + tokens → two encoders → fusion, (2) encode → stateful iterative decoder, (3) outer loop with inner refinement.

**Exit:** all three demos run without editing the engine, interpreter or scheduler.

### Sync point with Track A
As soon as Ashutosh reproduces one denoiser call (A3, first row), wrap it as a `Component` and run it through a minimal graph with `SerialExecutor`. If the interface doesn't fit the real model, fix it **before** Stage 4 is built on top of it.

---

## Joint stages (all three)

### Stage 7 — Integrate DIAMOND through the runtime (led by Ashutosh)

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

### Stage 8 — Validate integrated execution
- Handwritten Needle = serial executor (same actions/noise).
- Batched = separate runs; batch-row order doesn't change results.
- Mixed horizons, denoise budgets and arrival times; mixed-step batches use the right sigmas.
- No dropped or duplicated frames; cancellation/failure clean up; scratch reuse can't corrupt outputs.
- No autograd history retained in long runs; Stage 5 demos still pass.

### Stage 9 — Benchmarks
Baselines: handwritten serial Needle → serial graph executor → fixed-cohort batched → continuously batched (→ optional handwritten continuous scheduler).

- Hold model, checkpoint, backend, dtype, actions/noise and work constant.
- Workloads: equal-length, staggered, mixed horizons, mixed denoise budgets, bursts; sweep load and batch limits.
- Metrics: p50/p95 latency (including admission wait), time to first frame, frames/s, requests/s, denoiser evals/s, batch occupancy, queue wait, scheduling overhead, peak memory.
- Ablate batching, continuous refill and mixed-step batching separately. Keep DIAMOND's default 3-step sampler visible in results.
- Save commands, configs, raw results and traces.

---

## Out of scope for now
Paged KV, prefix caching, offloading, distributed execution, advanced streaming, Metal backend work. The core interfaces should leave room for them.
