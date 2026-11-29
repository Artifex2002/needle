# Tiled matmul trial, arrival experiments and plots

This step keeps the proven CPU compaction improvement and rejects a slower
matmul candidate. It also expands serving measurements to eight requests at
active/batch caps four. Raw data include successes, regressions and the discarded
patch; no speculative kernel or conditional switch remains in production.

![CPU experiment overview](figures/cpu_evidence.png)

[Vector overview](figures/cpu_evidence.svg),
[plotted numeric data](figures/cpu_evidence.data.json),
[plot input/output hashes](figures/cpu_evidence.manifest.json).

## Shape profile and rejected candidate

The shape-level profile identifies the largest batch-1 tiled-matmul costs:
`(4096,576,64)` takes about 0.093 s across eight calls and `(4096,1152,64)` about
0.070 s across three calls. These are convolution-sized products, not evidence
that the Python loop for batched attention matmul is the dominant cost.

The candidate accumulates one output row across the entire reduction before
writing it, instead of updating the output tile between reduction tiles. It
preserves the tile-k/inner-k order. Seven captured old-kernel regression cases,
including long reductions and mixed magnitudes, match output bits exactly.
Pinned DIAMOND profile output bits at batches 1/2 also match.

The performance result is negative:

| Diagnostic | Kept kernel | Candidate | Change in elapsed time |
| --- | ---: | ---: | ---: |
| Batch-1 unprofiled call median | 0.445 s | 0.550 s | +23.6% |
| Batch-2 unprofiled call median | 0.904 s | 1.142 s | +26.4% |
| Batch-1 profiled tiled-matmul primitive | 0.232 s | 0.346 s | slower |
| Batch-2 profiled tiled-matmul primitive | 0.478 s | 0.697 s | slower |

Each unprofiled median uses three warmed repeats. These diagnostic passes are
not an alternating end-to-end A/B throughput campaign. They are sufficient to
reject this candidate; no speedup is claimed. Compaction time remains similar.
The exact reason for the slowdown is not established: register allocation,
cache behavior and instruction scheduling would need additional evidence.

[Control profile](results/tiled_matmul_trial/control.json),
[candidate profile](results/tiled_matmul_trial/candidate.json),
[rejected patch](results/tiled_matmul_trial/rejected_candidate.patch),
[rejected source snapshot](results/tiled_matmul_trial/rejected_candidate.cc),
[artifact manifest and output arrays](results/tiled_matmul_trial/manifest.json).
The production C++ source and binary are restored to the `f69bc82` implementation.
The rejected source is evidence only and is not compiled by normal builds.

## Staggered and burst arrivals

Same pinned Breakout weights, own Needle float32 native CPU, three Euler steps,
two frames per request. Eight requests, four active slots, batch cap four,
three alternating-order repeats per workload/mode. Staggered requests arrive
one second apart; bursts contain two requests every two seconds. Warmup and
loading are outside timed runs; there are no overlapping timing jobs.

Every mode and repeat passes exact result and work checks: **16 frames and 48
denoiser rows**, eight completed requests, no failed/unfinished requests.
Actual denoiser batches reach four. All CPU kernel/model code is unchanged from
the restored `f69bc82` baseline.

| Workload | Mode | Frames/s median | Completion p50 | First-frame p50 |
| --- | --- | ---: | ---: | ---: |
| Staggered | Handwritten | 0.726 | 8.87 s | 7.51 s |
| Staggered | Continuous | 0.737 | 11.46 s | 6.03 s |
| Bursts | Handwritten | 0.730 | 9.30 s | 7.93 s |
| Bursts | Continuous | 0.741 | 13.15 s | 7.77 s |

Paired continuous/handwritten throughput ratios are **0.996–1.018** for
staggered arrivals and **1.010–1.041** for bursts (burst paired median about
1.011). Bursts have a small positive throughput effect in all three pairs;
staggered effects straddle parity. This is not a general scheduling-win claim.
The latency cost and the earlier staggered first frame are both part of the
result. All values are descriptive for this small sample and one offered-load
point per workload, not statistically established tail SLOs.

![Arrival latency trade-offs](figures/cpu_arrival_latency.png)

[Vector latency plot](figures/cpu_arrival_latency.svg),
[all results/traces](results/arrival_expansion/results.json),
[summary CSV](results/arrival_expansion/summary.csv),
[command](results/arrival_expansion/command.txt).
Plots show individual repeats and label diagnostic timings separately from
benchmark throughput. Lines represent medians, not confidence intervals.

## Verification and reproduce

Combined backend/runtime/harness/Diamond suites: **317 passed, 1 skipped** on
NumPy and **386 passed, 7 skipped** on NDArray. New matmul fixtures cover seven
cases and preserve original output bits; the candidate passed them before it was
removed. Ruff, artifact/source hashes and bitwise profile comparisons pass.
The legacy `mugrade` and CIFAR dataset limitations from the previous step remain;
no new grader dependency or data was installed.

```sh
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=nd PYTHONPATH=needle_implementation/python python needle_implementation/tools/diamond_profile.py --out .reference/diamond/profile-layouts-fresh
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=nd PYTHONPATH=needle_implementation/python python needle_implementation/tools/diamond_benchmark.py --requests 8 --frames 2 --repeats 3 --max-active 4 --batch-cap 4 --gap 1 --workloads staggered bursts --executors handwritten continuous --out .reference/diamond/arrivals-fresh
MPLCONFIGDIR=/tmp/needle-evidence-mpl python needle_implementation/tools/plot_diamond_evidence.py
```

Plotting uses Matplotlib and NumPy in analysis tooling only. It regenerates PNG,
SVG, plotted data and provenance from saved JSON without loading any model. The
new matmul golden fixtures are from our prior CPU implementation, not an
independent high-precision oracle. Independent original-DIAMOND quantization
parity remains open. No CUDA experiment was run.

See [remaining work](remaining_work.md) for the next gates and exit criteria.
