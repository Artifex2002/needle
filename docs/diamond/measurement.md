# Step 4: native measurement mechanisms

**Status: implementation and CPU checks complete; CUDA build/validation pending
user-run Colab evidence.** No GPU benchmark is enabled. The native timing and
GPU byte-counter code must pass the new notebook's mechanism tests and current
correctness campaign before results can be used for performance comparisons.

## Implementation and contract

`needle.measurement` exposes:

```python
from needle import measurement
measurement.synchronize('cuda')
with measurement.CudaTimer('cuda') as timer:
    output = own_needle_work()
ms = timer.elapsed_ms

baseline = measurement.reset_peak_allocation_stats('cuda')
# Run a complete, non-overlapping workload window.
stats = measurement.allocation_stats('cuda')
driver = measurement.memory_info('cuda')
```

CUDA synchronization calls `cudaGetLastError` and `cudaDeviceSynchronize`, checking
both return statuses. It copies no tensor data to the host. The timer creates
native CUDA events, records them on stream 0 (the stream used by existing own
kernels), waits on the end event and reads elapsed milliseconds. An unrecorded
event, wrong current device, not-ready/error interval or failed timing scope
cannot produce a valid result. A timer is one-use. A Python exception inside
its context is preserved; there is no fabricated elapsed time.

NVIDIA documents [event elapsed time and completion](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html)
and [device synchronization](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DEVICE.html).
The event interval is a **default-stream envelope**, not a sum of kernel times:
host submission gaps and other interleaved stream-0 work may enter it. Completed
wall time is recorded separately. The validation uses a pre-window device fence,
an end-event wait, and no per-component output readback. It does not establish
cross-stream, multi-GPU or concurrent-request timing isolation.

Native CPU/CUDA `Array` ownership increments live/peak payload bytes and buffer
counts only after successful allocation, and decrements after release. Views
share their native handle and do not count again; compaction does allocate.
Overflowing byte-size requests are rejected before allocator entry. Failed CUDA
frees retain conservative live counts and increment `failed_frees`; such results
must not be treated as trustworthy successful cleanup. The shared accounting
header locks updates/snapshots/resets. Resetting peaks sets them to **current
live** ownership, preserving existing weights/inputs and cumulative counters;
`peak_epoch` identifies resets. CUDA counters are keyed by device ID. Overlapping
independent peak-measurement windows are unsupported.

These counters measure **backend Array payload bytes**. They exclude allocator
padding, C++/Python objects, NumPy host buffers, CUDA events/context, other
libraries and other processes. They are not process RSS or total resident VRAM
peak. `memory_info` separately reports the driver's instantaneous free/total
bytes using [cudaMemGetInfo](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html).
No equality with driver free-memory deltas is assumed. NumPy backend counters
raise `NotImplementedError`; they do not invent native byte estimates.

The implementation stays in the backend/API and diagnostic tools. Model forwards
do not gain timers, stream handling or bookkeeping. Existing numerical kernels
are unchanged. The benchmark harness's CUDA rejection guard remains in place
until the user-run measurement results are reviewed; having the API is not
itself evidence of valid GPU benchmark numbers.

## Colab validation

Use `notebooks/diamond_cuda_measurement.ipynb`. It follows the step-3 isolated
Python/reference setup and first rebuilds/reruns the corrected full CUDA
correctness campaign against the new source. The step-4 validator checks that
campaign's commit and every recorded source/binary hash before using it.
It then requires six executed GPU mechanism tests plus native CPU ownership tests:

- Unrecorded events fail; recorded events complete and yield nonnegative time.
- Known-sized allocations, views, compaction and peak resets give exact counts.
- Overflow rejection does not change live bytes; driver queries are separately scoped.
- Real queued work finishes under native fences/events while Tensor/NDArray host
  readback is forbidden; event duration fits the completed wall-time envelope.
- The CUDA benchmark rejection guard is still active.

Seven repeated 32-matmul trials validate the event/wall mechanism; their durations
are diagnostics, with no speed or throughput threshold. Three warmed real
Breakout denoiser waves record timing, output hashes and peak payload bytes.
After dropping each output, live bytes/buffer counts must return exactly to the
pre-wave model/input baseline. After model/input release, the fresh measurement
process must own zero native CUDA Array payload bytes. Output equality is checked
outside the timed scope. Allocation failure/free failure counts must not grow
during successful model waves.

The notebook retains setup/build/test logs, current correctness reports, raw
numerical arrays and measurement JSON in its downloadable ZIP. On failure, keep
the original failed attempt. No synchronization/timing flag or numerical
tolerance is relaxed to force success. The primary report is
`results/measurement/report.json`; both it and `results/summary.json` must pass.

## Local CPU evidence and cost

The CPU extension builds successfully with Python 3.13.9/CMake 4.2.3 and pybind11
2.13.6 on this Mac. Direct backend tests cover precise ownership, alias lifetimes,
compaction, reset semantics and overflowing requests. A separate compiled C++
thread test performs 20,000 allocation/free updates with concurrent snapshots and
peak resets; it also checks conservative failed-free accounting. CPU tests cover
timer state/exception handling with fake events; those are not GPU timing proof.

[Raw CPU cost controls](results/measurement_preparation/cpu_control/summary.json)
use alternating old/new, new/old, old/new subprocess pairs. Each process measures
five 100,000-pair `Array(128)` allocation/free loops and a warmed two-frame/six-row
DIAMOND workload through the repository's own benchmark harness. Only the loaded
CPU extension differs; binary hashes, raw timings, work counts and matching
output digest `a9b5bc178458` are retained. The old source is available at
`00633cf`; the new extension includes accounting and overflow guards.

The paired median allocation/free cost rises **6.4%** in that tight micro loop.
The three real-model wall-time ratios are approximately 0.996, 0.983 and 0.990.
No slowdown was observed in this tiny model control, but three cross-process
pairs cannot exclude small regressions or establish an improvement. This is an
instrumentation-cost check, not a speedup, scheduler advantage, GPU result or
representative workload matrix. GPU host-side allocation overhead remains to be
measured. Reproduce each isolated package/binary selection with
`tools/measurement_cpu_control.py --out <new-json-path>` and the corresponding
`PYTHONPATH`; original raw records describe the exact loaded binary.

## What remains

Review the user-run CUDA build, six mechanism tests, repeated event/wall records,
real-model peak/reset/release behavior and the rerun corrected correctness gates.
Then connect validated synchronization and native-memory metrics to the benchmark
harness with accurate first-output/completion semantics. Step 5 measures the
four execution modes, arrivals/concurrency/budgets, latency tails and same-hardware
original-framework baselines. Neither this API nor the earlier T4 correctness
campaign establishes a performance gain or total VRAM peak.
