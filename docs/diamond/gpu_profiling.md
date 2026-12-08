# Diagnostic GPU profiling experiments

The comparative notebook now adds separate diagnostic replays after the benchmark
matrix. They cover the existing Needle DIAMOND observation pipeline: handwritten,
serial graph, fixed cohort and continuous batching on four simultaneous requests,
then continuous batching with eight mixed-budget requests and four staggered
arrivals. Each request has two frames and up to three denoiser steps. These are
small representative diagnostic cases, not a replacement for the standard load
matrix or a profile of every deployment. The original-framework baseline remains
in the uninstrumented matrix; these profiles investigate our own implementation.

Every replay requires current-source CUDA correctness and measurement evidence.
Each process loads the pinned checkpoint, warms the case, then completes two
uninstrumented control replays. Profiling must preserve the exact output hashes,
frame count and denoiser-row count. Continuous/equal must exercise real batching.
Loading, warmup, hash readbacks and benchmark-only completion-event observers are
outside capture. Workload-boundary native synchronization remains visible.
Python and NDArray host readbacks are forbidden during the captured workload.
All timings here are perturbed diagnostic timings; none enter benchmark CSVs.

## What is collected

| Replay | Evidence | Report use |
| --- | --- | --- |
| Python calls | `host.pstats`, cumulative text and `host.csv` | Locate expensive Python/native call paths and waits. Self/cumulative wall time includes blocking; it is not pure CPU compute. |
| Native bindings | `native_calls.csv`, call counts and matmul/compact/setitem shapes | Identify repeated allocations, submissions and layout work. Host binding wall time is not GPU kernel duration. |
| Nsight Systems | `.nsys-rep`, read-only SQLite analysis, kernel/API/copy-time/copy-byte CSV summaries | Inspect actual CUDA kernels, CUDA API/launch calls, transfers, synchronization and activity gaps. |

Each passing worker also saves a scheduler trace and exact output SHA-256 values.
PNG/SVG plots show top host-call and native-binding wall time separately. A third
plot, available only with supported Nsight activity tables, separates the union
of observed kernel/copy/memset intervals from uncovered intervals between the
first and last captured activity. Overlapping operations are not double-counted;
devices are analyzed separately. This is not whole-GPU utilization: capture
head/tail, other processes and uncaptured activity are excluded. An uncovered
interval alone does not prove physical GPU idleness or a CPU bottleneck.

## Run and retain results

Run the updated `notebooks/diamond_gpu_benchmark.ipynb` on a GPU. The profiling
cell defaults to `RUN_PROFILING=True`; `NSYS_PATH=None` searches common locations.
It creates a fresh `results/profiling/attempt-NNN` directory on each execution and
always allows the final download cell to package failures. `summary.json` and
`profile_coverage.csv` distinguish passing host/native profiles from complete
Nsight coverage. Missing tools, incompatible exports and failed captures remain
unavailable/partial/failed, never a green complete profile.

Nsight Systems CLI must already be installed on the GPU host. Its availability
and tracing permissions are not guaranteed on Colab. See the
[official installation page](https://developer.nvidia.com/nsight-systems/get-started)
for an Nsight-equipped GPU environment if the cell reports unavailable. The
notebook does not install privileged profilers or change host permissions.
This availability limitation does not invalidate completed benchmark data; it
leaves kernel-level profiling pending. Native profiler range markers are exposed
by our own CUDA extension; no external ML framework is added to Needle.

The driver follows the [Nsight Systems capture-range documentation](https://docs.nvidia.com/nsight-systems/UserGuide/index.html):
CUDA/OS-runtime tracing, CPU sampling/context-switch tracing disabled, and
`cudaProfilerStart/Stop` around the workload. The
[analysis guide](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html)
describes `cuda_gpu_kern_sum`, `cuda_api_sum`, `cuda_gpu_mem_time_sum` and
`cuda_gpu_mem_size_sum`. Kernel and API percentages have different summed-time
denominators; neither is application wall-time utilization and they cannot be
added. Timing overlap and blocked APIs require inspecting the timeline.

The ZIP retains raw traces, exports, profile objects, figures, commands, logs,
coverage and hashes; it can be larger than a benchmark-only ZIP. Open `.nsys-rep`
in Nsight Systems for call-to-kernel correlation. A suspected bottleneck remains
a hypothesis until linked to its code path and trace; validate any optimization
with a fresh uninstrumented A/B benchmark. No GPU trace or speedup has been
collected locally while preparing these experiments.

CLI after fresh correctness/measurement on the GPU machine:

```bash
PYTHONPATH=needle_implementation/python NEEDLE_BACKEND=nd python \
  needle_implementation/tools/run_diamond_gpu_profiles.py \
  --measurement /path/to/results/measurement/report.json \
  --out /path/to/results/profiling/attempt-000
# Optional: --nsys /path/to/nsys
```
