# Stage 8: pinned-checkpoint runtime validation

`tools/diamond_validate.py` runs the full generic validation harness on the pinned
Breakout checkpoint, using Needle implementations throughout. The independent
original-DIAMOND numerical comparison remains separate. This campaign tests
whether runtime execution preserves standalone Needle behavior, not Atari
quality or a performance gain.

## Results

Both CPU backends pass **18/18 checks** with exact comparisons:
[native CPU report](results/stage8/native.json),
[NumPy CPU report](results/stage8/numpy.json).

Each campaign covers 11 distinct deterministic request variants, performs 447
denoiser forwards / 511 denoiser-row evaluations including baselines, replays
and retries, and forms batches of two. Both request submission orders match;
three requests join while others are active in each arrival test. All nine
streamed frames match isolated runtime order and values in each mode. Final
runtime results match the handwritten standalone sampler.

In each cancellation check three requests are cancelled and one survivor matches
isolated execution; engines are empty afterward. Transient failure retries are
clean. Permanent scheduler failure also fails one batch-mate, as allowed by the
recorded policy; cleanup and surviving requests pass.

Both memory modes process six requests across two waves, with live Tensor counts
258 to 261, within the configured allowance of eight. This measures live objects,
not native allocation bytes, and does not prove zero retention or long-run memory
stability. No autograd history is found across 41 committed node outputs/states
per mode. Implementation code remains at commit `46ac8c9`; this step adds only
the runner, evidence and documentation. Ruff and all report/input/source-hash
integrity checks pass. Prior regression suites remain 285 passed / 1 skipped
(NumPy) and 353 passed / 7 skipped (NDArray); they were not rerun for this
tooling/documentation-only step.

## Reproduce

Use the existing pinned checkpoint/plain-array export and compiled CPU backend.
From the repository root, run into new output directories:

```sh
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=nd PYTHONPATH=needle_implementation/python python needle_implementation/tools/diamond_validate.py --out .reference/diamond/stage8-native-fresh
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=np PYTHONPATH=needle_implementation/python python needle_implementation/tools/diamond_validate.py --out .reference/diamond/stage8-numpy-fresh
```

The command prints progress by check and writes `report.json`, including failures,
then exits nonzero if any check fails. It imports no external ML framework and
runs only on CPU. Check durations include correctness instrumentation and are
not latency/throughput benchmark data.

## Campaign definition

- The exact pinned Breakout denoiser/config/weights used in A2–A3.
- Four primary requests, two active slots, seed 1 for loop-limit selection.
- Primary `(frames, denoise steps)` pairs: `(2,2)`, `(3,3)`, `(1,1)`, `(3,3)`.
- A deterministic uniform normalized synthetic observation history, categorical
  actions and normal noise per request. Input generation seed is `2026 + index`.
- Engine and continuous-scheduler modes. Batching must actually occur.
- Exact comparisons: rtol=0, atol=0. No tolerance relaxation or substituted pixels.
- Reverse submission order and one seeded permutation, staggered arrivals,
  differing loop limits and frame streams.
- Cancellation, transient errors after a forward (two failures before retry),
  permanent forward failure and cleanup of remaining requests.
- No retained autograd graph; two request waves of three requests per mode,
  plus a warmup, checking cleanup and live tensor counts.

The runner records hashes for every generated request index/limits/input array,
asserts reproducibility whenever an input is regenerated, and saves code hashes
for the model, runtime, harness and runner. Denoiser call/row counts include all
baselines, replays and retries; they are correctness-work accounting, not
throughput measurements. Progress wrappers only affect this diagnostic process.

## What a pass does and does not establish

The harness reports 18 checks across engine/scheduler modes. Its result details
show actual batch size, emission counts, cancellations, cleanup and tensor
counts, rather than inferring them from successful completion.

Permanent forward failure currently has batch-level scope: batch-mates may also
fail. `strict_failure_isolation=False` is recorded explicitly. The campaign
checks cleanup and unaffected survivors; it does not establish that one bad
request can never fail a peer. This is an open serving policy decision, not a
silent passing guarantee.

The memory checks measure live Needle Tensor objects and declared state entries.
DIAMOND declares no StateStore entries because history is carried by graph
edges. Zero declared state entries therefore does not mean zero history/noise
memory. Two waves are a regression probe, not a proof of bounded native/device
bytes, peak working memory or long-duration stability.

The data are synthetic and cover one checkpoint on CPU at concurrency two.
They do not establish real Atari rollout quality, other checkpoint behavior,
higher-concurrency stability or CUDA correctness. The original reference's
quantization differences in [precision diagnosis](a3_precision.md) remain open.

## After the CPU gate

Resolve the remaining benchmark accounting issues next: equal frame counts,
denoiser-row counts distinct from graph-node work, synchronization without an
output copy per component, and correctly labeled native/device memory metrics.
Then compare handwritten serial, serial graph, fixed-cohort and continuous
batching at equal completed work. Keep failed/unfinished requests and latency
regressions visible. See [benchmark readiness](benchmark_readiness.md).

Before CUDA experiments, provide a user-run Colab notebook, build/test the
Needle CUDA backend there and rerun correctness checks on that hardware.
