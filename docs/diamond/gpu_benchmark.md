# Comparative GPU observation-serving benchmark

This is the next project deliverable: benchmark the implemented DIAMOND
observation pipeline, without adding reward/end or policy as prerequisites.
`notebooks/diamond_gpu_benchmark.ipynb` builds the current code, reruns corrected
CUDA correctness and step-4 measurement checks, then compares the four Needle
modes and a separately isolated original-DIAMOND serial CUDA baseline.
No new GPU experiment has been run locally; the integration is CPU-tested and
GPU results remain pending the user-run notebook.

## Timing definition

Throughput uses completed workload wall time between native device fences.
There is no per-component or per-request synchronization and no output-to-host
copy inside the timed workload. Two readiness events per request mark first
frame and completion. After the final workload drain, a final event is bracketed
by host clock reads; earlier GPU-event intervals are correlated to that bracket.
Request records retain enqueue times and the estimated GPU-ready timestamps.
The report retains calibration width plus a 5us-per-side resolution allowance and any causal-clamp adjustment;
large causal inconsistencies fail instead of manufacturing a latency result.
These are GPU-ready latency estimates, not network/client delivery times or
hard cross-clock error bounds. The event-record observation overhead is included
in all modes. Calibration/digest/parity processing occurs after the throughput
clock stops. CPU submission timings are not mislabeled GPU execution or scheduler
overhead; those fields are suppressed in GPU summaries.

GPU benchmarking is explicitly gated by `BenchConfig.cuda_measurement_report`.
The passing step-4 report must link to clean-source passing correctness and all
recorded sources/binaries must still match. Old A5000 reports cannot authorize a
changed harness. Approval is scoped to a benchmark call, not a persistent global
flag. Ordinary CUDA timing calls remain rejected without that evidence. GPU
arrival clocks must be real, not virtual.

## Experiment matrix and interpretation

`standard` has 28 configurations: concurrency/batch caps (1,1), (4,1), (4,4),
(8,4); equal arrivals, mixed 1/4-frame horizons, mixed 1/3-step budgets, staggered
arrivals and two-request bursts at gaps .05/.5 seconds. Each configuration has
16 independent seeded requests and three alternating-order repeats. All caps
share the same generated inputs; every mode and the framework baseline consume
identical pinned weights, history/action/noise inputs and expected work.
Benchmark histories are seeded synthetic normalized inputs; the prerequisite
correctness campaign separately includes real Breakout windows. This measures
serving work, not Atari reward or perceptual quality.
No-batching and same-step ablations accompany the four main Needle modes.
`report` is the shorter option for an initial report: 12 configurations, caps
(1,1), (4,1), (4,4), equal/mixed-horizon/mixed-budget/staggered workloads,
eight requests, two-frame maximum horizons and three repeats. Staggered arrivals
use a .2-second gap. All six Needle modes, four separate fresh-process memory
passes, original-framework baselines, numerical gates and profiling remain.
It excludes bursts, active capacity eight, four-frame horizons and the arrival
rate sweep. It can answer the core batching/runtime comparison under these
smaller workloads; its numbers and coverage are not the standard matrix's.
With eight requests per repeat, p95 is especially coarse and descriptive.
`smoke` has four small configurations and is only a plumbing check.

Every Needle repetition requires exact result agreement and expected frame/row
counts. Failed, cancelled or unfinished runs cannot pass. The original-framework
baseline first passes the unchanged local precision/quantization policy on the
96 saved same-input CPU-oracle calls. Free-rollout pixel equality across
frameworks is not assumed or silently substituted. The original baseline is
serial observation generation, with supplied noise injected into the original
sampler; it includes framework/kernel/allocation and noise-injection differences.
It contextualizes results rather than isolating scheduler gains.

The original baseline uses a third venv with float32 torch 2.4.1, CUDA 12.1 wheels
from the [official previous-version instructions](https://docs.pytorch.org/get-started/previous-versions/).
TF32 and autocast are disabled and deterministic algorithms enabled. The own
Needle environment remains framework-free. CPU reference validation stays in
its existing separate CPU-only environment. Resolved packages and GPU mapping
are retained. CUDA toolkit/runtime versions may differ between own and original
framework binaries; both are explicitly recorded rather than called identical
kernels. Process-family order alternates across adjacent configurations; this
is not a paired same-case cross-process statistical control. Repeat ranges and
finite-sample p95 values are descriptive, not confidence bounds or universal wins.

Native memory is measured in separate fresh processes, one mode/configuration
per process after warmup. No tracemalloc changes the throughput run. Payload
baseline, peak, incremental peak and post-output cleanup counts are retained;
cleanup must return to the prepared-model baseline. These are own backend Array
payload bytes, not total resident VRAM. Original-framework allocator memory is
not mixed into that comparison.

## Running and preserving evidence

Run notebook cells in order on one GPU; the third venv downloads a CUDA framework
wheel. The notebook keeps `standard` as the default. Choose `report` explicitly for shorter experiments with reduced coverage. `START_CASE`/`STOP_CASE` split it
into chunks. Rerun the matrix cell with the same live runtime to resume: passed
jobs are reused and failed attempts get new directories/logs. A changed plan or
measurement source hash cannot silently resume. The last cell downloads the full
ZIP, including failures. Do not reset the runtime before saving it.

`matrix.latest.json` describes the selected session; `complete_matrix` separately
indicates whether every planned job has a passing report. A passing partial
session is not a finished selected matrix. `complete_matrix` means completion
of that named profile; `full_standard_matrix` is true only for a complete
standard run. CSV rows and plot titles retain the selected profile. `scorecard.csv`, per-case PNG/SVG
charts and source-hash manifests accompany raw repetition records and traces.
Plots use within-case comparisons, throughput repeat ranges and descriptive
first-frame/completion p95 values; missing cases stay visible in the manifest.
Successful jobs are not evidence that failed configurations can be omitted from
the final conclusion.

CLI on the GPU machine, after fresh correctness/measurement:

```bash
PYTHONPATH=needle_implementation/python NEEDLE_BACKEND=nd python \
  needle_implementation/tools/run_diamond_gpu_matrix.py \
  --measurement /path/to/results/measurement/report.json \
  --baseline-python /path/to/original-gpu-env/bin/python \
  --out /path/to/matrix --profile report
# Add --resume and optional --start-case/--stop-case for later chunks.
python needle_implementation/tools/plot_gpu_matrix.py /path/to/matrix
```

The final conclusion must compare throughput against first-frame/completion
latency and native payload cost, report failures and all tested load points, and
separate a runtime/batching gain from a framework/kernel difference. No speedup
is established until this GPU evidence exists and is reviewed.

## Separate profiling experiments

The notebook also includes [diagnostic profiling replays](gpu_profiling.md),
with Python profiles, native binding counts/shapes and optional Nsight Systems
kernel/API/transfer timelines. Instrumented data is stored separately from the
comparison matrix. Missing Nsight coverage is explicit and does not manufacture
a kernel-level conclusion.

## Time versus coverage

The compact profile reduces the number of declared model evaluations; it does
not establish that throughput or tail latency will equal the longer workloads.
Measured repeat counts and all controls are retained. Report the selected profile,
request count, horizon and excluded loads with every conclusion. Expand to
standard when longer horizons, burst sensitivity or capacity-eight behavior
matter. Reusing a previous run from different hardware/source/evidence, running
competing benchmark processes on one GPU, or removing correctness gates would
compromise comparability. None of those shortcuts is used here.

[Declared-work accounting](results/compact_matrix_preparation/declared_work.json)
counts 152,448 own denoiser rows for standard versus 15,840 for report, including
the current mode warmups, measured repeats and separate memory passes: 89.6%
fewer declared rows. This is a CPU plan calculation, not an elapsed-time speedup.
Downloads, correctness and profiling do not shrink in that proportion; batching
also changes cost per row. A provisional budget of roughly 45–90 minutes on
hardware comparable to the previous A5000 run needs a real notebook run to
confirm. Slower hosts and profiler behavior can extend it.
