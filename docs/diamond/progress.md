# M* on Needle + DIAMOND: progress

## Current position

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
on both backends; see [Stage 8 evidence](stage8_validation.md). CUDA and real-model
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
| Stage 9 real-model benchmarks | CPU profile, kernel A/B and first ablations complete | The initial pilot had no scheduling gain. Profile-guided CPU compaction now improves handwritten/continuous throughput by paired medians 1.54×/1.51×; mixed-budget ablations show grouping without a material scheduling gain. See [controlled evidence](cpu_compaction.md). A row-accumulator matmul trial is rejected after slowdown; new eight-request arrivals at active/batch caps four show small throughput effects and latency trade-offs. See [current evidence](tiled_matmul_and_arrivals.md) and [remaining gates](remaining_work.md). Broader sweeps, memory counters and CUDA remain open. |

## Current validation

On this Mac, all work was CPU-only. Current combined runtime/harness/Diamond
suites: **317 passed, 1 skipped** on the NumPy backend;
**386 passed, 7 skipped** on NDArray (NumPy device plus compiled C++ CPU device).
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

## Runtime review follow-ups still open

The operator work has not fixed the earlier runtime review findings:

1. The default oldest-node scheduler can repeatedly select a declined queue and
   starve executable work.
2. max_retained is an admission threshold rather than a strict retained-result
   bound when already-active requests finish.
3. Existing state validation can call Tensor.numpy even for compatible tensors;
   the runtime state path needs device-resident handling before CUDA measurement.
4. State reads expose mutable committed tensors; the rollback/mutation contract
   needs to be explicit and tested.
DIAMOND history ownership is now resolved through explicit graph edges, without
changing the owner-only StateHandle contract. The generic state issues above
remain open; this adapter declares no persistent StateStore entries.

The reference harness also needs its real-model measurement checks before Stage 9:
consistent frame/evaluation accounting, device memory measurement, and timing
that does not add an output-to-host copy after every component. Batch-failure
isolation remains a documented policy question. Passing current CPU tests does
not establish that these follow-ups are resolved.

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
on that branch. CUDA trig/floor source is present but has not been compiled or run;
notify the user and provide a Colab notebook before any GPU experiment or baseline.

## Immediate next work

The initial precision investigation is complete for these fixtures. Native
batch 1 has one local quantization crossing; native batch 2 and NumPy batch 1
each have two. The first crossing also occurs between reference float32/float64;
the additional crossings do not. All 27 identical-input raw calls pass the
original tolerance. Keep strict pixel failures visible and expand numerical
coverage before claiming general fidelity. Stage 7 frame/denoise loops and the real DIAMOND harness spec are now
implemented. The pinned-checkpoint CPU Stage 8 campaign now passes on both
backends with exact comparisons, including cleanup and repeated waves. CPU benchmark accounting/timing is now fixed and regression-tested. The clean-revision [CPU pilot](cpu_benchmark_pilot.md) is complete and shows no
consistent throughput gain. CPU compaction profiling and controlled A/B now demonstrate a backend gain,
while initial mixed-budget scheduling ablations remain near throughput parity.
The next shape-level profile and row-accumulator trial are complete; the slower
candidate was discarded and production remains on the proven kernel. Eight-request
arrival/burst tests and reproducible PNG/SVG evidence are now recorded. Next
prioritize [runtime hardening and GPU correctness preparation](remaining_work.md),
then broader workload/load coverage from
[benchmark readiness](benchmark_readiness.md). The DIAMOND action embedding host readback
is resolved by its new device-resident path; the generic legacy embedding is
unchanged. Higher concurrency/data coverage, earlier review follow-ups, native
batched-kernel performance work and CUDA/benchmark validation remain pending.
