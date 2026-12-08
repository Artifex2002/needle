# M* on Needle + DIAMOND: progress

## Current position

Steps 1 and 2 now pass their pinned CPU gates: [runtime hardening](runtime_hardening.md)
and [expanded numerical acceptance](cpu_acceptance.md). The latter uses an explicit
precision-aware local mapping policy; strict free-rollout equality still fails
and is retained in reports/plots. [User-run T4 functional correctness now passes
review](cuda_t4_review.md); the original aggregate failure from a mis-scoped CPU
benchmark is preserved. [Native measurement APIs](measurement.md) are now implemented and CPU-tested;
CUDA measurement validation and performance coverage remain next.

A0/A1 CPU reference and operator work is complete for the pinned target. A2's
own Needle observation denoiser, checkpoint-array loader and early graph node
are implemented. First raw denoiser calls pass the original CPU tolerance at
batches 1 and 2. One batch-1 quantized pixel differs by one bin; batch 2 is exact
after quantization. The A3 three-step sampler and three-frame rollout now run on CPU;
strict checkpoint rollout parity remains open (1/3/5 differing pixel values, each
one quantization bin). Identical-input diagnostics now isolate the numerical
crossings: all nine raw calls pass at batches 1/2, and correcting only the
identified crossing values in a diagnostic rerun restores every rollout state
exactly. See [precision evidence](a3_precision.md); this is not a production fix.
The full runtime loop graph and real-model harness spec are now implemented;
see [Stage 7 evidence](stage7_runtime.md). The broader pinned-checkpoint CPU validation campaign now passes all 18 checks
on both backends; see [Stage 8 evidence](stage8_validation.md). Functional CUDA correctness is now reviewed on T4; CUDA performance
benchmarks remain pending.

| Milestone | Status | Evidence / remaining gate |
| --- | --- | --- |
| Sync local Needle with GitHub | Complete | Fast-forwarded clean main to a7e2bf4; subsequent work is on codex/diamond-reference-pin. |
| Graph/runtime foundations, Stages 1-5 | Existing implementation, CPU regression-tested | Graph/Walk interpreter, lifecycle/state, scheduler, local serving and demos run through the current tests; review follow-ups below remain open. |
| A0 reference pin | Complete | Immutable DIAMOND commit, Breakout checkpoint/config revision, checksums, precision/preprocessing/sampler conventions. |
| A0 inventory and fixtures | Complete for synthetic CPU reference | Strict checkpoint load, weights/layout mapping, module and tensor-op inventory; 709 arrays reproducible across two fresh processes. |
| A1 GroupNorm/AdaGroupNorm/SiLU | Implemented and CPU-validated | Outputs and input/parameter/conditioning gradients, numeric stress cases, finite differences. |
| A1 sin/cos/concat/splits | Implemented and CPU-validated | Outputs, first/second derivatives, unequal splits and saved-checkpoint Fourier calculation. |
| A1 nearest upsample/clamp/floor/quantization | Implemented and CPU-validated | Exact output/reference equality, gradients where defined, all uint8 bins and boundary cases. |
| A1 existing-operator audit | Covered CPU gate passed | Checkpoint-backed convolution/embedding/conditioning/middle attention and scalar/per-row EDM checks; see [audit](a1_existing_ops.md). |
| A2 blocks, U-Net and Needle weight loader | Implemented for pinned config | All 235 parameters/Fourier buffer loaded; raw-output gates pass; blocks checked against independent reference precision. See [A2 report](a2_model.md). |
| A3 one call / one frame / rollout | Sampler/rollout implemented; strict numerical gate open | Independent control oracles pass. Real-checkpoint CPU runs at batches 1/2 finish with 1/3/5 one-bin pixel differences; see [A3 report](a3_sampling.md). |
| A4 performance groundwork | Pending | Profile actual U-Net and replace Python-loop batched matmul as justified; GPU experiments through user-run Colab. |
| Stage 7 integrated Diamond runtime | Implemented; initial CPU gate passed | Full nested loops, explicit history edges, row-specific sigma; real Breakout serial/scheduler results exactly match standalone at batches up to 2. |
| Stage 8 real-model CPU validation | Covered CPU gate passed; broader hardware/data coverage open | Pinned Breakout passes all 18 checks on native and NumPy CPU, including order, arrivals, mixed limits, cleanup, streams and repeated waves; see [Stage 8 evidence](stage8_validation.md). |
| Stage 9 real-model benchmarks | CPU profile, kernel A/B and first ablations complete | The initial pilot had no scheduling gain. Profile-guided CPU compaction now improves handwritten/continuous throughput by paired medians 1.54×/1.51×; mixed-budget ablations show grouping without a material scheduling gain. See [controlled evidence](cpu_compaction.md). A row-accumulator matmul trial is rejected after slowdown; new eight-request arrivals at active/batch caps four show small throughput effects and latency trade-offs. See [current evidence](tiled_matmul_and_arrivals.md) and [remaining gates](remaining_work.md). Broader sweeps, native memory counters and CUDA timing/benchmarks remain open. |

## Current validation

On this Mac, all work was CPU-only. Current combined runtime/harness/Diamond
suites: **337 passed, 1 skipped** on the NumPy backend;
**408 passed, 7 skipped** on NDArray (NumPy device plus compiled C++ CPU device).
The CPU-only legacy convolution selection passes 92 cases (training dataset cases excluded); the legacy NDArray course suite cannot collect without mugrade. The direct backend suite now has 24 cases: 17 bit-level copy tests and seven original-kernel matmul regressions. Counts differ because NDArray parametrizes both CPU devices. Skips concern
float64/device-specific checks. New reference exporters are isolated; implementation
and tests load plain arrays without PyTorch. Ruff and integrity checks passed.

Reports: [normalization](a1_normalization.md), [trig/concat](a1_trig_concat.md),
[image operations](a1_image.md), [existing-operator audit](a1_existing_ops.md),
[operator checklist](operator_audit.md), [A2 model/loader/parity](a2_model.md), [A3 sampling](a3_sampling.md), [precision diagnosis](a3_precision.md),
[benchmark readiness](benchmark_readiness.md), [Stage 7 runtime](stage7_runtime.md), [Stage 8 validation](stage8_validation.md).

Reference subtleties are recorded rather than hidden: low-variance GroupNorm
checks use float64 accuracy oracles, and one reference direct-call pixel changes
quantized bin across batch sizes despite only about 5.6e-6 raw-output difference.
Synthetic reference fixtures do not measure rollout quality or Atari preprocessing.

## Runtime review follow-ups

The declined-queue fairness, strict retained-result bounds, compatible-device
conversion and mutable state-read issues are fixed; see [mechanisms and negative
controls](runtime_hardening.md). State snapshots cost device copies; no speedup
is claimed. DIAMOND retains explicit edge ownership for history.

Native device-memory accounting and GPU synchronization/timing remain open.
Batch failure continues to apply the documented group-level retry policy; these
CPU gates do not establish per-row failure isolation or CUDA correctness.

## Local commits and working state

| Commit | Scope |
| --- | --- |
| addaa36 | Pin DIAMOND Breakout reference and implementation boundaries. |
| c22b2ae | Reproducible CPU reference exporter, inventory, weights and fixtures. |
| 5ac5485 | Needle GroupNorm, adaptive GroupNorm and stable SiLU. |
| ad22308 | Differentiable trigonometry, native CPU support and concatenation. |
| cdd4d94 | Integer nearest upsampling, clamp/floor, exact DIAMOND quantization. |
| db96370 | DIAMOND operator audits, scalar/stride fixes and fixture integrity. |

A2 was committed as `a700e34` and pushed with all earlier local commits to
`origin/codex/diamond-reference-pin`. A3 adds the sampler, independent control
fixtures/tests, rollout diagnostic tool and reports. Stage 7 adds the full runtime rollout graph and harness spec; all work stays
on that branch. CUDA trig/floor source was subsequently compiled and exercised in the user-run T4 campaign;
notify the user and provide a Colab notebook before any GPU experiment or baseline.

## Immediate next work

The requested runtime and pinned-checkpoint numerical CPU gates are complete.
[Expanded acceptance](cpu_acceptance.md) covers real observations, more synthetic
seeds and eight-frame rollouts on both backends. Raw strict tolerances pass;
quantized boundary crossings and propagated free-run differences remain explicit.
The full suites pass 337 NumPy and 408 NDArray tests, with existing skips.

[Step 3 functional CUDA correctness is reviewed on T4](cuda_t4_review.md). The
original runner aggregate is failed solely by a CPU benchmark selected in error;
the corrected runner selection is locally tested and awaits GPU confirmation.
Step 4 now has [native synchronization/timing and Array payload counters](measurement.md),
CPU validation and cost controls. CUDA mechanism evidence is pending the user-run
measurement notebook; benchmark timing stays blocked until review; step 5 expands
performance workloads and the original-framework baseline on identical hardware.
No CUDA experiments may run before notifying the user and providing the notebook.
More CPU kernel work should follow a measured bottleneck; the rejected tiled
candidate remains discarded. See [remaining work](remaining_work.md).

## Comparative GPU notebook

The [comparative observation-serving notebook](gpu_benchmark.md) now wires evidence-gated native workload fences, deferred GPU-ready first-frame/completion events, separate native-memory passes, four modes/ablations and an isolated original-framework CUDA serial baseline. CPU orchestration/regression checks pass; GPU matrix execution and performance conclusions remain pending. No reward/end or actor–critic port is required for this milestone.

## Diagnostic profiling notebook extension

Separate host-call, native-binding/shape and optional Nsight Systems CUDA
experiments now accompany the comparative notebook. Exact outputs and completed
work are checked on the same warmed observation workloads. Profiled timings do
not enter the benchmark scorecard. See [coverage and interpretation](gpu_profiling.md).
CPU controls are preparation evidence only; GPU captures and their analysis remain
pending the user-run notebook. Nsight CLI availability is explicitly checked.

## Shorter comparative report option

The notebook now offers a 12-case `report` matrix with eight requests, up to two
frames and three repeats. Four main modes, two ablations, fresh-process memory,
original-framework baselines and separate profiling are retained. Standard
coverage remains available unchanged. The shorter profile supports conclusions
about its tested workloads only; it is not equivalent data or tail precision.
See [profiles and limitations](gpu_benchmark.md). GPU elapsed-time savings remain
unmeasured; local checks establish reduced declared work and unchanged controls.
