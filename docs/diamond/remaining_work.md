# Remaining work after the CPU profiling/arrival experiments

## Current position

The observation denoiser, standalone sampler and nested runtime rollout are
implemented using Needle. The pinned-checkpoint CPU lifecycle campaign passes.
Consistent frame/evaluation accounting and repeated benchmark checks exist. A
controlled compaction change gives a shared CPU backend gain; the next matmul
candidate was rejected. Arrival tests show small throughput effects and an
explicit first-frame/completion latency trade-off. This is a single-process
observation-serving baseline, not full original-M* feature parity or GPU proof.

## Next gates, in priority order

| Work | Concrete next deliverable / acceptance evidence |
| --- | --- |
| Numerical/reference acceptance | Preserve the existing strict failures and precision diagnostics. Define the accepted raw/block/quantization criteria before presenting performance as model fidelity. Add real normalized Atari observations, more seeds/checkpoints and longer rollouts; current data are synthetic Breakout inputs. |
| Generic runtime hardening | Fix/test oldest-queue starvation when a component declines work; make retained-result bounds and state-read mutation/rollback contracts explicit; avoid `.numpy()` when StateStore receives compatible device tensors. DIAMOND's explicit edges avoid the state-copy path, but that does not fix the generic composite server. |
| Colab CUDA correctness | Provide the user-run notebook before GPU work. Build own CUDA operators and run primitive, checkpoint, batching/isolation and lifecycle checks on the actual GPU; record device/toolchain/source/binary pins. This Mac has performed no CUDA experiment. |
| GPU measurement and memory | Implement/test a native synchronization/timing API without copying output after every component. Keep CUDA benchmark timing disabled until it is valid. Add native CPU/device allocation counters; current Python/Tensor-object metrics cannot establish device/native peak bytes. |
| Representative performance matrix | With target throughput and first-frame/completion latency objectives explicit, compare all four modes on the same backend and same completed work. Expand arrivals, horizons, budgets, burst sizes, active concurrency and independent batch caps. Use more requests, seeds and repeats; publish latency tails, failures, unfinished work and saturation load. Include no-batching/refill/same-step ablations. |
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

The next concrete implementation priority is generic runtime hardening while the
GPU correctness notebook is prepared. More CPU kernel changes should wait for a
specific measured mechanism, not the assumption that every plausible loop change
will help.
