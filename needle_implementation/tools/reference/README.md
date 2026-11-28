# DIAMOND reference-only tooling

This directory runs the **original** DIAMOND as an oracle for validation and
benchmark preparation. It is not part of Needle's model implementation and must
never be imported from `python/needle/`. Its exported arrays require only NumPy
to read; no framework is required by the future Needle model/weight loader.

All execution in this step is CPU-only. For CUDA experiments, notify the user
first and provide a Colab notebook for them to run. Do not infer CUDA support
from these results or run GPU experiments on this Mac.

## Recreate the CPU oracle

From the repository root, first obtain the pinned artifacts and source checkout
as documented in `docs/diamond/README.md`. Then:

```bash
python3.10 -m venv .reference/diamond/venv
.reference/diamond/venv/bin/python -m pip install -r docs/diamond/requirements.fixture.lock.txt
WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 .reference/diamond/venv/bin/python needle_implementation/tools/reference/export_diamond.py
```

The resolved dependency snapshot was exercised on macOS arm64, Python 3.10.19.
It includes `wandb` and OmegaConf because upstream's module imports pull in its
training utilities, even though no training/logging is performed. No model code
is patched or stubbed; no Atari emulator or ROMs are needed for synthetic inputs.
An existing `--out` directory is rejected so earlier evidence isn't overwritten.

Repeat in a new process with the exact stored arrays:

```bash
WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 .reference/diamond/venv/bin/python needle_implementation/tools/reference/export_diamond.py --inputs .reference/diamond/fixtures/inputs.npz --out .reference/diamond/fixtures-repeat
```

Verify integrity without PyTorch (any Python environment with NumPy):

```bash
python needle_implementation/tools/reference/verify_diamond.py docs/diamond/fixtures
python needle_implementation/tools/reference/verify_diamond.py .reference/diamond/fixtures --compare .reference/diamond/fixtures-repeat
python -m unittest discover -s needle_implementation/tools/reference -p 'test_*.py' -v
```

Verification checks archive names, array names/shapes/dtypes, finite values,
logical array SHA-256 hashes, and auxiliary metadata file hashes. Integrity is
not numerical parity: future Needle outputs must still be compared to fixtures.

## Outputs and semantics

- `weights.reference.npz`: every denoiser parameter/buffer, original reference
  names relative to `denoiser.` and original layouts.
- `weights.needle.npz`: the same names with Conv2d weights OIHW -> HWIO and
  Linear weights `(out,in)` -> `(in,out)`. Other arrays, including embedding
  weights, GroupNorm affine vectors, and saved Fourier buffers, retain their
  layout. These are array mapping rules; there is no Needle model loader yet.
- `weight_mapping.json`: complete parameter/buffer kinds, shapes, and conversions.
- `inputs.npz`: one master batch of two synthetic histories, direct-call inputs,
  and three-frame rollout noise/actions. Batch 1 uses the first row; batch 2
  uses both. `history_uint8`: `(B,T,C,H,W)`; `actions`: `(B,T)`;
  `direct_noisy_frame`: `(B,C,H,W)`; `direct_sigma`: `(B,)`;
  `frame_noise`: `(F,B,C,H,W)`; `next_actions`: `(F,B)`.
- `expected.b1.npz` / `expected.b2.npz`: normalized inputs, sigma schedule,
  raw denoiser output, EDM coefficients, quantized predictions, frame outputs,
  and complete Euler trajectories. A trajectory is `(steps+1,B,C,H,W)`.
  Scalar-sigma frame coefficients are broadcastable singleton shapes, whereas
  direct-call coefficients have per-row sigma. Preserve that distinction.
- `blocks.b1.npz`: per-module block outputs for one real denoiser call. Hooks
  collect tensor references and convert only after operation tracing finishes,
  so fixture copying doesn't contaminate the executed-operation inventory.
- `inventory.json` / `inventory.md`: module call counts and observed tensor
  operations, separately for one denoiser call and one full three-step frame.
  The frame trace supplies saved noise instead of measuring RNG generation.
- `requirements.resolved.txt`: actual installed reference package versions.
- `manifest.json`: pins, exporter hashes, environment, checks, tolerances,
  cross-batch diagnostics, array layouts, and array-content hashes.

`sample()` is run unmodified with its initial random draw replaced by a saved
noise tensor. Its final frame and all Euler states must match the exporter's
explicit replay exactly. Actions and history updates mirror the world-model
observation path in upstream `WorldModelEnv.step`; reward/end, policy execution,
termination resets, and emulator preprocessing are outside this fixture scope.

The complete archives are cached under `.reference/diamond/fixtures/`. The
checked-in compact fixture set contains inputs, batch-1/batch-2 expected results,
and metadata. Large weight and per-block archives remain in the ignored cache;
the compact manifest retains their expected array hashes under
`external_archives`. Regenerate the full export and verify it before using them.

## Numerical comparisons

Same-environment repeats and native-sampler/replay checks require exact equality.
For future Needle float32 block outputs, begin with `rtol=1e-4, atol=1e-5`, inspect
errors per block, and justify changes rather than widening tolerances globally.

The executed CPU reference itself has a batch-sensitive direct-call edge case:
raw batch-1 versus batch-2 first-row outputs differ by approximately 5.6e-6, and
one pixel crosses a uint8 quantization boundary (difference 2/255 after mapping
back to [-1,1]). All three saved rollout frames for that row match exactly.
This is evidence to compare raw values before quantization and inspect quantized
bin disagreements separately. It does not establish an acceptable Needle error
budget or excuse errors in its operators. See manifest diagnostics for exact values.

## A1 primitive oracle

`export_normalization.py` exports CPU forward/backward fixtures for GroupNorm,
DIAMOND AdaGroupNorm, and SiLU. It includes float64 accuracy oracles for low-variance
stress cases. See `docs/diamond/a1_normalization.md` for regeneration and validation.

`export_trig_concat.py` exports sin/cos, variable-size concatenation, and actual
DIAMOND Fourier-buffer output/input-gradient oracles. See
`docs/diamond/a1_trig_concat.md` for CPU validation and regeneration commands.

`export_image_ops.py` exports integer nearest upsample, clamp/floor, and original
DIAMOND quantization fixtures, including uint8-bin boundaries. See
`docs/diamond/a1_image.md` and `docs/diamond/progress.md` for current validation.

`export_existing_ops.py` exports checkpoint-backed convolution, conditioning,
embedding, full middle-attention, and EDM coefficient oracles. See
`docs/diamond/a1_existing_ops.md` for the targeted CPU gate, regression fixes,
float64 long-reduction oracle, and remaining device-readback follow-up.

`export_a2_reference.py` reproduces original float32 blocks exactly and exports
independent float64 precision oracles plus the actual 64x64 normalization probe.
The Needle-only `tools/diamond_parity.py` checks full calls and the early one-node
graph. See `docs/diamond/a2_model.md` for gates, quantized boundary differences,
CPU regeneration commands and the remaining A3 work.
