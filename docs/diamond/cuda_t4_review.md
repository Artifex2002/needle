# Review of the first user-run T4 evidence

The pinned Breakout observation-model CUDA correctness checks pass review on the
user's Tesla T4. The original runner's aggregate status is **failed** because it
also selected a CPU benchmark accounting test. Preserve that status: no report
was edited to manufacture a green run. The corrected runner has not been rerun
on GPU. Functional correctness evidence is sufficient to begin step 4; confirm
the corrected runner selection during the next user-run GPU campaign.

## Verified provenance

Input: `needle-step3-2nll7fx5-evidence.zip`, SHA256
`ab42edbfcfbc80d6ed3cdbf7446cc3ddd8ec215918b620d4f5075f1e2ef7bd4f`.
All 65 bundle file hashes verify. All 136 recorded non-binary source hashes match
immutable tested commit `404416e1e9aff21e06cf3ce0474070d61d1cb75c`; its tracked
worktree was clean. The compiled CPU/CUDA extension hashes are retained in the
original summary. The notebook bootstrap was recovered manually using
`venv --without-pip` plus get-pip, visible in the setup command log; this does not
change the tested model/kernel source revision.

Hardware/toolchain: Tesla T4 (sm_75, 15360 MiB reported), driver 580.82.07,
nvcc 13.0.88, GNU 13.3.0, CMake 3.26.4, Python 3.11.11. The driver/toolkit versions
are established by the logs, not inferred from the GPU model.

## Outcomes

| Check | Result |
| --- | --- |
| Native CUDA configure/build and actual allocation/kernel/readback | pass |
| External ML framework absent from Needle environment | pass; reference framework remains CPU-only in a separate environment |
| CUDA/Diamond test suite | 153 pass, 7 expected NumPy-only skips, 1 out-of-scope CPU benchmark failure |
| Dedicated CUDA kernel tests | all 12 pass |
| State ownership suite | 15 pass, including 2 explicitly CUDA-parameterized cases |
| Identical-input raw denoiser comparison | all 96 pass original atol=1e-5, rtol=1e-4 |
| Declared raw/prequantization/quantization acceptance | pass; original policy unchanged |
| Exact noise/schedule/history/action protocol | all 4 eight-frame cases pass |
| Real runtime parity | exact standalone/serial/batched results, 16 frames, 48 scheduled denoiser rows, batch 2 |
| Host readback guard inside rollout/runtime | pass |
| Real-checkpoint lifecycle checks | all 18 pass |

There are 11 differing local quantized values across 11 denoiser calls, each at
most one code from the original float32 reference. Strict free-rollout equality
still fails: up to 42/12288 differing channel values in a frame, maximum absolute
difference 0.04705888 (six normalized code intervals). These remain separate
from accepted local mapping tolerances. The saved GPU arrays and float32/float64
oracle were independently rechecked on the Mac CPU and reproduce the supplied
numerical report exactly.

[Review receipt](results/cuda_t4_20261201/review.json),
[original failed aggregate](results/cuda_t4_20261201/summary.json),
[pytest XML](results/cuda_t4_20261201/primitives.xml),
[numerics](results/cuda_t4_20261201/numerics.json),
[runtime](results/cuda_t4_20261201/runtime.json), and
[lifecycle](results/cuda_t4_20261201/lifecycle.json) are retained with full logs
and manifests. Large raw arrays remain in the ignored local archive under
`.reference/diamond/cuda-evidence/needle-step3-2nll7fx5/`; the original ZIP is
identified by its hash above.

## The single failure and correction

`test_benchmark_counts_real_denoiser_work_and_streams_first_frame[cuda()]`
called `run_benchmark`, which called `sync_device('cuda()')` and raised the
intentional `NotImplementedError` before benchmark execution. The traceback is
in [the unmodified test log](results/cuda_t4_20261201/primitives.log).
This is a runner-scoping defect, not evidence of a CUDA numerical or model defect.

The test now has the registered `cpu_benchmark` marker. The CUDA correctness
runner selects `-m 'not cpu_benchmark'`; ordinary CPU runs retain the test.
The production CUDA timing guard is unchanged, and its existing regression
`test_cuda_timing_is_rejected_before_execution` still passes. No kernel or model
implementation, numerical tolerance, or functional CUDA test was changed.
The refreshed notebook also follows the successful bootstrap recovery, retaining
the official pip installer and its hash in the evidence rather than relying on
Colab's system ensurepip. Bootstrap pip is pinned separately.

## Next: step 4

Implement native CUDA synchronization and an explicitly validated timing method,
then native allocation/live/peak-byte accounting. Validate those mechanisms on a
user-run GPU notebook before enabling CUDA benchmarks. Avoid per-component
output-to-host timing fences. Only then run step 5's same-hardware four-mode
throughput/first-frame/completion-latency matrix and original-framework baseline.

The current logs are correctness diagnostics, not performance measurements.
No speedup or native peak-memory claim follows from them. Lifecycle memory checks
count Tensor objects, not allocator bytes; the documented permanent-batch failure
policy can also fail a batch-mate. Full-agent reward/end/policy, other checkpoints,
other GPUs and distributed execution remain outside this evidence.

Local validation of the runner-scoping change: 49 targeted tests pass, including
CPU benchmark accounting and the intentional CUDA timing-rejection regression.
The full suites pass 341 NumPy tests/13 skips and 412 NDArray tests/19 skips.
No new CUDA experiment was launched locally and no kernel/model change was made.
