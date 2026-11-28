# A3 precision diagnosis: local error versus rollout propagation

The initial investigation is complete for the saved three-frame Breakout fixture.
All nine raw denoiser calls pass the original rtol=1e-4, atol=1e-5 when each is
supplied the exact reference state and history. This holds on native CPU at
batches 1/2 and NumPy at batch 1: 27 calls total. All pre-quantization outputs
also pass the same tolerance. Strict quantized-output parity still fails.

| Run | Maximum raw absolute error over nine calls | Local differing quantized values | Diagnostic replacement makes every rollout state exact |
| --- | --- | --- | --- |
| Native CPU, batch 1 | 1.05947e-5 | 1 | Yes |
| Native CPU, batch 2 | 9.77516e-6 | 2 | Yes |
| NumPy CPU, batch 1 | 1.12206e-5 | 2 | Yes |

Evidence: [native batch 1](results/a3_precision/native_b1.json),
[native batch 2](results/a3_precision/native_b2.json),
[NumPy batch 1](results/a3_precision/numpy_b1.json).

## What was checked

The separate reference exporter loads the pinned original DIAMOND and checkpoint,
replays every saved reference state/history/sigma in float32, and asserts bitwise
reproduction of the saved raw and quantized predictions. It then promotes those
same float32 inputs and weights to float64 and records raw, pre-quantization and
quantized outputs. Both batch sizes reproduce the original float32 fixtures
exactly. Manifests include revision/checkpoint pins, exporter hash and logical
array hashes: [batch 1](results/a3_precision/oracle_b1.manifest.json),
[batch 2](results/a3_precision/oracle_b2.manifest.json).

`diamond_rollout_precision.py` uses only Needle and plain arrays. It runs the
same nine calls independently, with Tensor/NDArray host reads forbidden during
each call. Large arrays stay ignored under `.reference/diamond/`. Implementation
code is unchanged from Needle commit `4b7024d`; the new tools add diagnostics.
These CPU runs are not performance benchmarks. Focused image-operation/sampler
regressions pass: NumPy 48 passed; NDArray 59 passed, 3 skipped. Ruff and
array/oracle/source-hash integrity checks also pass. The prior full regression
counts remain 274 passed, 1 skipped / 331 passed, 7 skipped; implementation code
was not changed in this diagnostic step.

The first crossing is frame 0, step 0, coordinate (batch 0, channel 2, y 27,
x 17). Native batch-1 values immediately before quantization are:

| Computation | Pre-quantization value | Pixel code |
| --- | --- | --- |
| Needle float32 | -0.9450979232788086 | 7 |
| Original float32 | -0.9450981020927429 | 6 |
| Original float64 | -0.9450979495714328 | 7 |

Thus the first code difference is also sensitive to the original model's
precision. Float64 is an independent precision comparison, not an exact-real
oracle or permission to discard every mismatch. Native batch 2 has an additional
crossing at frame 0, step 1, (1,0,62,10); NumPy batch 1 has another at frame 0,
step 0, (0,2,17,33). At those additional locations Needle disagrees with both
reference precisions. The reports retain these differences explicitly.

## Propagation experiment and its limits

For each run, a separate diagnostic replaces **only** the one/two identified
teacher-forced crossing values with their saved float32 reference predictions.
It then runs freely from the initial history with the original supplied actions
and noise. Every Euler trajectory state and therefore every output frame is
bitwise identical to the reference over all three frames.

This intervention demonstrates that these local crossing values suffice to
explain the observed rollout divergence on these fixtures. It is not a model
fix: production inference never substitutes reference pixels. The unmodified
rollout still has the recorded 1/3/5 one-bin output differences. All three
precision diagnostic CLIs intentionally exit 1 because the original strict
quantized comparison fails. No tolerance or implementation arithmetic was
changed to conceal it. Synthetic inputs and one Atari checkpoint do not
establish general rollout quality or fidelity.

## Reproduce

Use the existing pinned reference environment and CPU backend build. From the
repo root, use new directories for every run:

```sh
PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled .reference/diamond/venv/bin/python needle_implementation/tools/reference/export_rollout_precision.py --batch 1 --out .reference/diamond/a3-precision-fresh-b1
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=nd PYTHONPATH=needle_implementation/python python needle_implementation/tools/diamond_rollout_precision.py --batch 1 --oracle .reference/diamond/a3-precision-fresh-b1 --out .reference/diamond/a3-teacher-fresh-b1
```

Repeat with `--batch 2` and separate directories, or `NEEDLE_BACKEND=np` for the
NumPy run. The reference dependency boundary remains intact: PyTorch is used
only in `tools/reference/`; Needle executes both the calls and intervention.

## Next

Implement the full runtime denoise/rollout graph and real-model `ModelSpec`, with
per-row sigma schedules and history updates at frame boundaries. Validate it
against the handwritten Needle sampler while retaining the independent reference
mismatches. Expand numerical inputs and define an explicit acceptance policy
before claiming numerical completion. See [benchmark readiness](benchmark_readiness.md)
for the timing/accounting fixes and comparisons needed to establish any gain.
