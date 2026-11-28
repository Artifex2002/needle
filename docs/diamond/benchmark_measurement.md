# Benchmark measurement contract (schema 2)

The CPU harness now measures the four execution modes with consistent units and
checks every repetition. No model kernel or scheduler was optimized in this
step. This establishes measurement plumbing, not a speedup. The completed
[initial CPU pilot](cpu_benchmark_pilot.md) finds no consistent throughput gain
and records the latency cost explicitly.

## Corrected paths

- `ModelSpec.work_counts` declares expected frame/evaluation counts per request.
  `evaluation_nodes` identifies denoiser nodes. Instrumentation counts actual
  denoiser rows and forwards separately from all graph-node work. Each completed
  run must match declared work as well as numerical results.
- The handwritten reference gets `emit(frame)` and `evaluated(rows)` callbacks.
  It emits at frame commit, so time to first frame is observed during inference.
  Counts come from actual callbacks, not from copying the expected total.
- DIAMOND reuses validated device inputs in its standalone baseline. Optional
  sampler callbacks preserve default numerical behavior; `retain_frames=False`
  avoids retaining every diagnostic trajectory during a streamed timed rollout.
  Default correctness/fixture calls still retain their diagnostic records.
- Every repetition compares every request, including missing/extra/failed results.
  Later-repeat errors cannot be hidden by a passing first run. Non-finite numeric
  results cannot agree. Raw records/traces are saved for every repetition.
- Executor order alternates forward/reverse across repeats and is recorded.
  Loading and warmup occur before timed runs; result comparison and digesting
  happen after each run's wall-clock timer stops.
- All CPU kernels are synchronous. The harness no longer uses output copies as
  timing fences or synchronizes after every component. Unsupported devices fail
  before execution. CUDA benchmark timing remains disabled until Needle has a
  tested native synchronization interface; no CUDA build or experiment was run.
- `peak_python_memory_mb` labels the optional separate tracemalloc pass.
  Native/device allocation-byte metrics are unavailable (`None`), not fabricated.
  The old ambiguous `peak_memory_mb` key is removed in schema 2.
- `mean_batch_size` counts evaluation rows per denoiser forward. Occupancy uses
  request participation divided by the batch request cap, independently of active
  request capacity; `mean_batch_requests` makes that distinction explicit.

Generic specs without these work/stream hooks retain generic output semantics;
only specs declaring frames may label their output rate frames/s. Both DIAMOND
and the toy rollout declare these hooks. `forwards` remains all graph-node
forwards; `eval_forwards` is the separate denoiser forward count.

## Validation

Regression suites: NumPy **292 passed, 1 skipped**; NDArray **361 passed,
7 skipped**. New checks exercise early handwritten streaming, exact frames and
denoiser work on a real small Needle denoiser, discarded work callbacks, a
second-repeat result mismatch, non-finite results, configured occupancy and
rejection of CUDA timing before loading/executing any model. Refill is checked
through admission/completion ordering rather than asserting a speedup in a unit
test. Ruff and whitespace checks pass.

## CPU pilot

`tools/diamond_benchmark.py` loads the pinned Breakout denoiser and runs equal and
mixed-horizon requests through handwritten serial, serial graph, fixed cohorts
and continuous batching. It saves per-repeat wall/latency/work summaries,
per-request timestamps and scheduler traces, hardware/software metadata, input
hashes and source/native-extension hashes. It saves failures and exits nonzero
if any result or work-count gate fails.

Run from the repo root with a new output directory:

```sh
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=nd PYTHONPATH=needle_implementation/python python needle_implementation/tools/diamond_benchmark.py --requests 4 --frames 2 --repeats 3 --max-active 2 --batch-cap 2 --out .reference/diamond/benchmark-pilot-fresh
```

This is a small CPU pilot, not a comprehensive comparison. Four-request latency
percentiles are descriptive, and alternating three repeats cannot remove all
thermal/background-load variance. All arrivals are initially at zero; no offered
load sweep is included. The sampler uses three steps, the same checkpoint and
float32 backend, and the same per-request history/actions/noise across modes.
Independent original-DIAMOND quantization parity remains open.

Next expand workload types (arrivals/bursts/mixed budgets), concurrency and batch
caps, increase repeat/sample counts, profile actual hotspots and run the
batching/refill/mixed-step ablations. Keep native/device memory unavailable until
real counters exist. Provide a Colab notebook before any CUDA validation or
benchmarking. The original-framework comparison must be separate on identical
hardware and does not isolate scheduler gains.
