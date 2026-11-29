# CPU compaction: profile and controlled experiment

The initial four-mode pilot showed no consistent scheduler throughput gain. A
profile of the actual pinned denoiser identified CPU array compaction as the
largest primitive cost. This work changes the generic CPU copy implementation,
not the model equations, sampler or scheduler.

## Mechanism and profile

`Compact` previously called `StridedApply` for every float, computing an address
across all dimensions. The new implementation finds a contiguous suffix and
copies each suffix run with `memcpy`, traversing only the outer dimensions.
Singleton dimensions have no address effect. Broadcast, negative and gapped
strides end the suffix; views without a useful run use the existing traversal.
The output allocation is fresh, so source/destination ranges do not overlap.
No floating-point arithmetic is changed.

This covers both convolution im2col views (contiguous channel/window runs) and
tiled-matrix packing (contiguous tile rows), without model-specific caching or
alternate numerical paths.

[Before profile](results/cpu_compaction/profile_before.json) and
[after profile](results/cpu_compaction/profile_after.json) use the same checkpoint,
inputs and batches 1/2. Profiled and unprofiled timings are recorded separately;
profiled times are diagnostic, not end-to-end throughput comparisons. Profile
outputs are bitwise identical before/after at both batch sizes, and profiling
itself preserves output identity. Tensor host reads are forbidden inside forward.

## Correctness and scope

- 17 native CPU tests verify output bits against NumPy views, including arbitrary
  float bit patterns, offsets, gaps, broadcasts, negative strides, singleton
  strides, im2col and tiled packing. Copying preserves NaN payloads/signed zeros.
- Combined backend/runtime/harness/Diamond regressions: 310 passed, 1 skipped
  with NumPy selected; 379 passed, 7 skipped with NDArray selected. Direct backend
  tests always exercise compiled CPU when available, regardless of Tensor backend.
- Legacy convolution tests: 92 passed, 93 deselected with
  `pytest tests/hw4/test_conv.py -k 'ndarray_backend_cpu and not train_cifar10'`.
- Legacy NDArray suite could not collect because `mugrade` is absent; CIFAR
  training could not run because its dataset is absent. No grader dependency or
  dataset was installed. These are not reported as passing checks.
- A serving regression exposed a pre-existing test race: `events()` is a snapshot
  while a request may still be active; `result()` frees its event buffer. The test
  now waits for terminal status before snapshotting and collecting. Server/runtime
  code is unchanged.

## Controlled end-to-end method

`tools/diamond_compact_ab.py` builds control source from `7d53506` and the new
source using identical clang++ flags, without fast-math. Fresh child processes
run equal-horizon requests through handwritten and continuous modes, with four
requests, two frames, three denoiser steps, active/batch caps two and warmup.
Three paired trials alternate control/optimized order. Timed jobs never overlap.

Each trial must pass exact final-result/work gates: eight frames and 24 denoiser
rows in each mode. Source/binary hashes are checked against the loaded child
variant, and full results/traces are preserved. Source and extension replacement
is atomic; a finally block restores the optimized source and backend. Builds,
weight loading and warmup are excluded from measured run wall time.

The CPU experiment is specific to this backend, checkpoint and workloads. Any
improvement applies to both handwritten and graph execution; it must not be
presented as an isolated scheduling gain or extrapolated to CUDA. Independent
original-DIAMOND quantization parity and native/device memory counters remain
open.

## Measured CPU results

All three controlled pairs passed. Each variant runs exactly eight frames and 24 denoiser-row evaluations per mode; inputs match across all pairs. Compiler flags and Python harness are identical, with only the CPU compaction source/binary varied.

| Mode | Control frames/s median | Optimized frames/s median | Paired gain median | Paired range |
| --- | ---: | ---: | ---: | --- |
| handwritten | 0.482 | 0.744 | 1.543× | 1.539–1.549× |
| continuous | 0.483 | 0.732 | 1.513× | 1.511–1.534× |

This is a roughly **51–54% throughput improvement from the CPU copy implementation** on this Apple M3 workload. It improves the handwritten baseline too and is **not** an isolated M*-style scheduling speedup. Three pairs and a single equal-horizon operating point do not establish gains on other CPUs, models, loads or GPUs.

[Full comparison](results/cpu_compaction/comparison.json) links all six child reports, each with two execution modes and complete timing/work/provenance data. [Artifact manifest](results/cpu_compaction/manifest.json) hashes tracked reports. Builds and warmup are outside timed regions. Benchmark digests use the harness's five-decimal fingerprints; separate bit-level compaction tests and direct profile output arrays verify bit preservation.

On the profiled denoiser, batch-1 compaction drops from **0.365 s to 0.133 s**, while tiled matmul stays about **0.230 s**. Batch-2 compaction drops from **0.739 s to 0.281 s**, with tiled matmul about **0.464 s**. These diagnostic primitive profiles explain the mechanism; the controlled end-to-end harness supplies the throughput claim.

## Mixed-budget batching ablations

The optimized backend was also run with four active requests, batch cap two, two frames, budgets of one/three denoise steps and three alternating repeats. Every mode/repeat produces eight frames and evaluates 20 denoiser rows.

| Mode | Median frames/s | Denoiser forwards |
| --- | ---: | ---: |
| continuous | 0.895 | 11 |
| continuous_no_batching | 0.887 | 20 |
| continuous_same_step | 0.902 | 13 |

Continuous execution forms four batches with differing inner-denoise iteration positions per repeat (12 across the three repeats); neither ablation does. Its 11 forwards versus 20/13 establishes the grouping mechanism, but rates remain around 0.89–0.90 frames/s. There is no material scheduling throughput advantage established by this small test. [All ablation results/traces](results/cpu_compaction/mixed_budget_ablations/results.json).

## Reproduce and continue

Prepare the existing CPU build headers, then use new output directories:

```sh
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=nd PYTHONPATH=needle_implementation/python python needle_implementation/tools/diamond_profile.py --out .reference/diamond/profile-fresh
PYTHONDONTWRITEBYTECODE=1 python needle_implementation/tools/diamond_compact_ab.py --out .reference/diamond/compact-ab-fresh
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=nd PYTHONPATH=needle_implementation/python python needle_implementation/tools/diamond_benchmark.py --requests 4 --frames 2 --repeats 3 --max-active 4 --batch-cap 2 --workloads mixed_budgets --executors continuous continuous_no_batching continuous_same_step --out .reference/diamond/ablation-fresh
```

The benchmark CLI now also accepts `staggered` / `bursts` workloads and `--gap` in seconds. Burst generation keeps exactly the requested count even for odd sizes. Vary active capacity and batch cap independently; this run changes active capacity from two to four but is not a full sweep.

Next profile the now-largest primitive (tiled matmul) and remaining layout conversions before another optimization; expand arrival rates, request counts, concurrency/batch-cap sweeps and latency-tail samples. Add native/device memory counters before memory claims, and supply a user-run Colab notebook before CUDA validation/synchronization/profiling. No CUDA experiment was performed here.
