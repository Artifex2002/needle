# Initial CPU DIAMOND benchmark pilot

**No consistent throughput improvement was demonstrated on this CPU.** All final-result and work-count gates pass across every repetition. This is an initial measurement of the four Needle execution modes, not a comparison with original M* or the original DIAMOND framework stack.

Measured clean revision: `934403242c7f7c81d8a0a185756145a51d24901e`; CPU: **Apple M3**, float32 native C++ CPU backend. Four deterministic requests, two active slots, batch cap two, three Euler steps per frame, two warmup requests per mode, three alternating-order repeats. All arrivals are at zero.

Raw artifacts: [full results and all repetition traces](results/cpu_pilot/results.json), [summary CSV](results/cpu_pilot/summary.csv), [command](results/cpu_pilot/command.txt). Input, code and compiled-extension hashes and environment metadata are included.

## Observed results

Values below are medians over three repeats. Ranges are the observed repeat minimum and maximum, not confidence intervals.

| Workload | Executor | Frames/s median | Repeat range | Request latency p50 (s) |
| --- | --- | ---: | --- | ---: |
| equal | handwritten | 0.481 | 0.471–0.483 | 10.46 |
| equal | serial_graph | 0.477 | 0.477–0.481 | 10.36 |
| equal | fixed_cohort | 0.480 | 0.479–0.481 | 12.49 |
| equal | continuous | 0.481 | 0.478–0.481 | 12.47 |
| mixed_horizons | handwritten | 0.475 | 0.468–0.479 | 8.48 |
| mixed_horizons | serial_graph | 0.476 | 0.474–0.491 | 8.43 |
| mixed_horizons | fixed_cohort | 0.483 | 0.461–0.484 | 10.35 |
| mixed_horizons | continuous | 0.473 | 0.464–0.482 | 10.59 |

Equal horizons perform **8 frames / 24 denoiser-row evaluations** in every run. Mixed horizons perform **7 frames / 21 denoiser-row evaluations**. The handwritten and serial graph baselines use 24/21 denoiser forwards respectively; both batched modes use 12 forwards. Fewer forwards do not by themselves establish less computation or higher throughput.

Continuous/handwritten paired throughput ratios range from **0.994 to 1.020** for equal horizons and **0.967 to 1.016** for mixed horizons. Continuous/fixed-cohort ratios also cross 1 across the repeats. These runs do not demonstrate a repeatable batching/refill throughput win.

Latency did not improve: equal-horizon median request latency is **12.47 s** with continuous batching versus **10.46 s** handwritten; mixed horizons are **10.59 s** versus **8.48 s**. Four-request percentiles are descriptive only, but this latency cost must remain visible rather than reporting only throughput.

Graph modes spend more than 99.97% of measured busy time inside the instrumented component call (collate + forward + split). This supports profiling that path next. It does not identify which operator/kernel or Python substep dominates, and the remaining fraction is not a pure scheduler profile: it also includes ingestion and lifecycle bookkeeping.

## What is complete

- Full own-Needle observation denoiser and runtime rollout graph, with CPU lifecycle validation on the pinned checkpoint.
- Correct frame/denoiser accounting, true handwritten first-frame callbacks, every-repeat exact comparison, saved raw repetitions and alternating execution order.
- CPU pilot using the same inputs/checkpoint/backend/precision/work across handwritten serial, serial graph, fixed cohorts and continuous batching.

## Next experiments

1. Profile actual component execution on this workload before choosing a kernel optimization. The Python-loop batched matmul is a candidate, not an established bottleneck.
2. Expand request counts, active concurrency and batch caps independently; include staggered arrivals, bursts and mixed denoising budgets. Sweep offered load, use longer repeated runs and retain failures/unfinished requests and latency tails.
3. Run no-batching and same-step-only ablations to isolate batching, refill and mixed-step effects. Higher batching occupancy or fewer launches alone is insufficient evidence of a gain.
4. Add native allocation/device-memory counters before making peak-memory claims. Python-tracked memory is a separate metric; neither native nor device bytes were measured here.
5. Provide a user-run Colab notebook before CUDA experiments. Build/test Needle CUDA, implement/test native synchronization, rerun correctness on the device, then collect GPU timings. Do not extrapolate this CPU result to GPU behavior.
6. If comparing end-to-end against original DIAMOND, run its pinned reference separately on identical hardware/precision/inputs. That comparison includes framework/kernel differences; it does not isolate the runtime scheduler.

The independent original-DIAMOND quantization discrepancy remains documented in [precision diagnosis](a3_precision.md). This pilot establishes exact agreement among the Needle execution modes for these inputs, not independent reference numerical completion or Atari rollout quality.
