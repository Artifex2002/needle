# DIAMOND benchmark readiness

No general performance gain has been established. The CPU measurement fixes
are implemented and regression-tested; see [measurement contract](benchmark_measurement.md).
The [initial Apple M3 CPU pilot](cpu_benchmark_pilot.md) shows no consistent
throughput gain and worse batched request latency on these small workloads.
Follow-up [profile-guided CPU compaction](cpu_compaction.md) yields a measured
backend gain of 1.54×/1.51× in handwritten/continuous execution; scheduling gains
remain unestablished by the initial mixed-budget ablations. The working computation is the
Needle observation denoiser plus standalone Euler/frame-history rollout. The
runtime now schedules complete observation rollouts, and a real-model harness
spec exists. Initial serial/scheduler parity passes on the pinned Breakout
checkpoint. The pinned-checkpoint Stage 8 CPU campaign now passes 18/18 checks
on both native and NumPy backends. See [Stage 7 evidence](stage7_runtime.md) and
[Stage 8 results and limits](stage8_validation.md).

## Remaining work in execution order

| Step | Deliverable and acceptance evidence |
| --- | --- |
| 1. Record numerical boundaries | Identical-input float32/float64 oracles, per-call raw tolerances, explicit quantization mismatches, and unchanged strict rollout failures. Initial evidence is in [precision diagnosis](a3_precision.md). Expand beyond the current synthetic Breakout inputs before claiming general numerical fidelity. |
| 2. Full runtime DIAMOND adapter (implemented) | Graph nodes initialize supplied frame noise, execute each Euler step with row-specific sigma/next_sigma, commit history after the frame and emit it. Use generic nested loop limits; declare ownership or pass history explicitly between nodes. Share loaded weights. No scheduler or resource lifecycle hidden in model code. |
| 3. Real-model validation (covered CPU gate passed) | A DIAMOND `ModelSpec` is now available to the existing harness using the standalone sampler as its handwritten baseline. Validate serial/batched output, row permutations, mixed horizons/step budgets/arrivals, independent state and cancellation/failure cleanup. The pinned-checkpoint campaign passes these checks with actual batches of two. Higher concurrency/data/hardware coverage remains open. |
| 4. Runtime readiness | Resolve or test the scheduler starvation and state mutation/rollback follow-ups in progress.md. Remove compatible-tensor host copies in the state path before GPU timing. Verify no autograd or unbounded state/output retention over repeated request waves. |
| 5. Measurement fixes (CPU contract implemented) | Count frames and denoiser calls consistently in every executor; use real device synchronization and native/device memory measurement. Validate these with known-work workloads before a timed run. |
| 6. CPU timing and profiling | Use the same real workload and backend in all Needle modes, separating loading/warmup from steady state. Profile actual hotspots before optimizing; current matmul loops in Python are a candidate, not an established dominant cost. CPU results apply to this CPU only. |
| 7. CUDA validation and benchmarking | First provide a user-run Colab notebook. Build/test Needle CUDA kernels and rerun correctness/isolation gates on that device before collecting baseline or benchmark data. Pin the GPU, code, compiler/runtime, checkpoint and precision in the saved results. |

Stages 7/8 (steps 2-4 here) can proceed while the existing strict reference
pixel mismatch remains visible. That does not satisfy Track A's strict numerical
exit. An accepted numerical criterion must be explicit; do not change it only
to make a performance run qualify.

## Comparisons that answer different questions

| Comparison | Question |
| --- | --- |
| Handwritten serial Needle vs serial graph executor | What overhead does our runtime add for the same computation? |
| Serial graph vs fixed-cohort batching | Does batching improve throughput on this backend and workload? |
| Fixed cohorts vs continuous batching | Does admitting/refilling between rounds improve utilization or latency? |
| Continuous vs no-batching / same-step-only ablations | Which gains come from batching, refill or mixed-step grouping? |
| Original pinned DIAMOND vs Needle on identical hardware | How does the complete implementation compare with the original framework stack? This includes kernel/compiler differences and does not isolate scheduler gains. |

External frameworks are allowed only in the separate final reference/benchmark
baseline. Our model and serving implementation remain Needle-only.

## Historical measurement defects and current status

The following defects motivated the measurement work. Frame/evaluation counting,
per-component output copies and repeat checking are now fixed for the CPU harness;
see [the new contract](benchmark_measurement.md). Native/device memory and CUDA
synchronization remain open. The generic state-path issue is unchanged. The
old code paths below describe the review findings before those fixes:

- `needle_implementation/python/needle/harness/bench.py:sync_device` copies an
  output tensor to the host for CUDA. `Instrument._wrap` calls it after each
  component. This adds transfer/synchronization to component timings. Calls
  without output bundles perform no wait. Replace this with an actual backend
  synchronization/timing interface; preserve whole-request completion boundaries.
- `Handwritten._loop` counts one output per completed request, while
  `_Batched._on_commit` counts stream emissions. For a multi-frame request these
  are different units. Count **frames** explicitly in all modes and distinguish
  final request completion from first emitted frame.
- `RunResult.evals` derives from `Instrument.requests`, which counts every node
  group entry. A rollout graph adds initialize/commit/emit nodes; those must not
  become denoiser evaluations. Count denoiser rows separately. If request i has
  H_i frames and S_i denoise steps, expected frame work is sum(H_i) and expected
  denoiser work is sum(H_i*S_i). Also record batched forward count separately.
- `_peak_memory` uses `tracemalloc`; it does not establish peak native C++ tensor
  allocation or device-memory use. Label that metric Python memory and add the
  appropriate allocator/device counters before making bounded-memory claims.
- `runtime/state.py:StateStore.validate` calls `runtime/device.py:to_tensor`,
  whose configured-tensor path calls `.numpy()`. A device-resident denoiser does
  not guarantee a device-resident runtime state path.

## Initial experiment matrix

Keep the pinned checkpoint, dtype, backend, actions, noise and requested work
constant across executors. Start with the default three-step sampler and equal
horizons. Then add staggered arrivals, bursts, mixed horizons and mixed budgets.
Sweep batch caps and active concurrency independently, initially 1/2/4/8 and
larger only if memory allows. Use an open-loop arrival-rate sweep to expose
queueing and saturation; report offered load and unfinished/failed requests.

Record frames/s, requests/s, denoiser-row evaluations/s, p50/p95 end-to-end
latency (including queue/admission), time to first frame, batch occupancy,
scheduler/host time, device time and peak native/device memory. Preserve
per-request traces and raw results, not only summary averages. Keep correctness
capture/readbacks outside timed hot paths; run memory instrumentation separately.

Exclude checkpoint loading, input fixture generation and compilation from steady
state timing and report startup separately. Warm each tested shape/batch bucket,
use repeated alternating executor order and publish run-to-run spread. A gain
means a repeatable improvement on the target latency/throughput objective at
equal completed work and acceptable correctness, with regressions in other
workloads disclosed. A single faster configuration is not a general speedup.

The [next experiment report](tiled_matmul_and_arrivals.md) records a rejected
matmul candidate and eight-request arrival/burst tests with repeat/latency plots.
The [remaining-work checklist](remaining_work.md) gives the next concrete gates.
