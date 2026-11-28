# A3: supplied-noise Euler sampling and observation rollout

The standalone sampler is implemented using Needle operations only. It uses the
pinned original DIAMOND Euler equations with three denoiser calls per frame,
unit-normal noise supplied explicitly (no initial sigma scaling), fixed history
inside each frame, and action/history updates only at frame boundaries. It
returns the final Euler result without an extra quantization pass. Reward,
termination and policy simulation are outside this observation-only milestone.
Stage 7 runtime nested loops are still pending.

## Independent correctness evidence

`tools/reference/export_sampling.py` runs the pinned original CPU sampler with a
small deterministic synthetic denoiser. Its plain-array fixtures are checked in
under `fixtures/a3_sampling/`; they are control oracles, not model-quality tests.
They cover history lengths 1/2/4, batches 1/2, one/two/three Euler steps, and
multiple frames. The 19 new tests compare trajectories, histories and action
rotation, protect original inputs, reject unsupported configs/schedules, and
forbid Tensor host readback during sampling. General schedule checks use
rtol=2e-6, atol=1e-8; the pinned three-step schedule is bit-exact.

On this Mac, the combined runtime/harness/Diamond tests pass:

- NumPy: 274 passed, 1 skipped.
- NDArray: 331 passed, 7 skipped.

Run from `needle_implementation/`, replacing `np` with `nd` for the native suite:

```sh
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=np PYTHONPATH=python python -m pytest tests/runtime tests/harness tests/diamond -q -p no:cacheprovider
```

## Real checkpoint result: strict gate remains open

The pinned Breakout weights were run through three frames (nine denoiser calls)
on native CPU at batches 1/2 and NumPy at batch 1, using the saved input actions
and noise. These are correctness runs, not timing benchmarks. See
[CPU batch 1](results/a3/native_b1.json), [CPU batch 2](results/a3/native_b2.json),
and [NumPy batch 1](results/a3/numpy_b1.json).

All three runs pass the host-readback guard, retain no autograd, and use exactly
nine calls. The pinned schedule is exact. History/action/noise bookkeeping is
exact against control reconstruction using each run's own produced frames.
All nine isolated Euler updates, given identical reference states and denoised
predictions, have zero maximum absolute error on native CPU. This isolates the
Euler arithmetic from changes propagated through the denoiser and history.

All three runs differ from the reference at 1, 3 and 5 pixel codes respectively
across the three output frames, each differing by one bin (2/255 in normalized
space). Counts are channel values, not spatial pixel locations. These results
**fail** the original rtol=1e-4, atol=1e-5 gate: 23 of 34 diagnostic comparisons
fail. The CLI exits 1 deliberately and preserves every failure.

For native batch 1, the first raw denoiser output passes that tolerance
(maximum absolute error 1.0595e-5), while its quantized prediction already differs
at one value. Later raw outputs also fail as the trajectories diverge. The
location of the first divergence is consistent with quantization amplifying
small numerical differences; it does not establish that every later difference
has the same cause. A3 implementation is present; strict rollout acceptance and
Track A exit must not be marked complete.

Reproduce from the repo root after the reference setup and CPU backend build:

```sh
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=nd PYTHONPATH=needle_implementation/python python needle_implementation/tools/diamond_rollout_parity.py --batch 1 --frames 3 --out .reference/diamond/a3-fresh-b1
```

Use a new output directory for each run. Large output arrays remain ignored;
tracked reports include logical array hashes. Frameworks appear only in the
separate reference exporter. No CUDA experiments or performance claims were made.

## Next work

Capture the value immediately before the first quantization mismatch and compare
Needle with reference precision on identical inputs. Then teacher-force saved
reference states/history at later calls to distinguish local error from
propagation. Preserve strict failures rather than relaxing tolerances merely to
pass. After resolving/documenting that numerical gate, wire the same Euler step
into runtime denoise/rollout loops, with explicit history ownership and mixed
request limits, before claiming composite-serving or throughput results.
