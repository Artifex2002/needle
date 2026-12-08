# Remaining work after CPU runtime and numerical acceptance

## Current position

The observation denoiser, standalone sampler and nested runtime rollout are
implemented using Needle. The pinned-checkpoint CPU lifecycle campaign passes.
Consistent frame/evaluation accounting and repeated benchmark checks exist. A
controlled compaction change gives a shared CPU backend gain; the next matmul
candidate was rejected. Arrival tests show small throughput effects and an
explicit first-frame/completion latency trade-off. This is a single-process
observation-serving baseline, not full original-M* feature parity or GPU proof.

## Requested gate order

| Work | Concrete next deliverable / acceptance evidence |
| --- | --- |
| 1. Generic runtime hardening — CPU complete | Declined-queue fairness, reserved result capacity, mutation/rollback snapshots and compatible-device conversion now have fixes and failing-before/passing-after regressions. See [hardening evidence](runtime_hardening.md). |
| 2. Numerical/reference acceptance — pinned CPU gate complete | Two real windows, two synthetic seeds, eight frames/case, both backends. All 96 raw calls/backend pass strict tolerance; declared local precision/quantization gates pass. Strict free-rollout equality remains failing and plotted. See [acceptance evidence](cpu_acceptance.md). Other checkpoints/quality remain future coverage. |
| 3. Colab CUDA correctness | [Functional correctness reviewed on T4](cuda_t4_review.md): kernels, 96-call numerics, exact runtime parity and 18 lifecycle checks pass. Original aggregate failed only a mis-scoped CPU benchmark; corrected selection awaits GPU confirmation. Preserve original evidence. This Mac has performed no CUDA experiment. |
| 4. GPU measurement and memory | [Native APIs and validator implemented](measurement.md): CPU ownership/concurrency tests and cost controls complete; CUDA event/byte-counter build and validation pending user-run Colab evidence. Benchmark timing remains blocked. Counters cover native Array payload, not total resident VRAM. |
| 5. Representative performance matrix | [Comparative notebook and harness integration](gpu_benchmark.md) prepared; fresh user GPU execution/review remains. Compare all four modes on the same backend and same completed work. Expand arrivals, horizons, budgets, burst sizes, active concurrency and independent batch caps. Use more requests, seeds and repeats; publish latency tails, failures, unfinished work and saturation load. Include no-batching/refill/same-step ablations. |
| Measured kernel work | Profile the actual deployment device before more tuning. CPU tiled matmul and layout conversion remain candidates; the row-accumulator trial is already ruled out in its tested form. Native batched matmul remains open, but the CPU profile does not establish it as the biggest current cost. Keep only independently correct changes that improve the measured objective. |
| Original-framework baseline | Separately run the pinned original DIAMOND on identical hardware, dtype, preprocessing, sampler settings and supplied actions/noise. This comparison includes kernel/framework differences; the four Needle modes isolate runtime/batching effects. No original-framework speed comparison has been made. |

The present graph generates observations only. Reward/end prediction and the
policy/actor-critic are not implemented in Needle; add them and their parity gates
if the target benchmark is the complete DIAMOND agent/world-model pipeline rather
than the observation-rollout workload in the current plan.

## Evidence to keep for each experiment

Keep the question/hypothesis, one isolated change, pinned inputs/work counts,
actual commands/hardware/compiler and code/binary hashes, uninstrumented repeated
measurements, correctness results, raw records/traces, failures, and the keep or
reject decision. Plots should expose repeat spread and latency trade-offs and
link to their data. Diagnostic profile timings are not throughput claims.

Step 4 native synchronization/timing and allocation APIs are implemented and
CPU-tested. The next evidence is the [user-run measurement notebook](measurement.md),
which also reruns corrected CUDA correctness on the new source. Confirm the corrected correctness-runner selection alongside the
next user-run GPU campaign; the existing T4 evidence already establishes the
covered functional model gates. Steps 1 and 2 remain closed for their stated CPU
scope. Strict free-rollout equality, other checkpoints and full-agent quality
are not implied by those gates. No CUDA experiment has run on this Mac.
