# A1 progress: sin/cos, concatenation, and Fourier-feature math

## Implementation

- `ops.sin(x)` and `ops.cos(x)` use selected-backend elementwise primitives with
  Needle autograd rules `sin'=cos`, `cos'=-sin`. Their gradients stay
  differentiable, including second derivatives.
- NDArray has `sin`/`cos` methods and functional wrappers. The native C++ CPU
  backend applies standard-library scalar sin/cos in its own elementwise loop;
  the existing NumPy device has corresponding primitive functions. Noncompact
  arrays are compacted on their current device before kernel execution.
- `ops.concatenate(tensors, axis=0)` allocates on the input device and copies
  each input into its output slice. It supports different sizes along the joined
  axis, negative axes, and one input. It does not call a framework concat or move
  tensor contents through NumPy/host memory on the native backend.
- `ops.split_sections(x, sizes, axis=0)` splits into explicitly sized tensors
  while preserving rank. Concatenation's backward uses those input sizes;
  split's backward concatenates. Shared inputs and higher-order differentiation
  therefore retain their gradients.
- Concat requires equal dtypes/devices and equal non-axis dimensions. Scalar,
  zero-length, and empty input sequences are rejected; the current NDArray
  slicing implementation expects nonempty extents. DIAMOND's target tensors
  satisfy this contract. This is separate from runtime-only `concat_rows`.

CUDA sinf/cosf kernel source and bindings were added using the existing unary
kernel macro. **CUDA was neither compiled nor executed.** Only CPU support is
validated. Before GPU experiments or baseline/benchmark collection, tell the user
and provide a Colab notebook for them to run; this development machine is a Mac.

## Reference coverage

`tools/reference/export_trig_concat.py` runs in the isolated CPU reference
Python environment (torch 2.4.1, NumPy 1.26.0). It exports 10 cases / 55 plain
arrays to `docs/diamond/fixtures/a1_trig_concat/`; implementation tests import no
PyTorch. Cases include angle boundaries and values up to +/-10000, transposed
inputs, multiple concat axes, unequal channel/batch sizes, and singleton input.

An integration case uses the original DIAMOND `FourierFeatures` module and the
actual saved checkpoint buffer `denoiser.inner_model.noise_emb.weight`. The
Needle test reconstructs the same calculation from its own operations:

```python
angles = (noise.reshape((batch, 1)) * (2 * math.pi)) @ weight
features = ops.concatenate([ops.cos(angles), ops.sin(angles)], axis=-1)
```

Scaling the input **before** matmul matches the upstream operation order.
Forward results and input gradients match the exported oracle. The fixed buffer
is not trainable. This tests the numerical path, not a completed Needle DIAMOND
model adapter; assembling and loading the actual model remains later work.

The test gate uses forward `rtol=1e-5, atol=1e-6`, and the same gradient bounds
except Fourier input gradients allow `atol=1e-4` for their reduction over 256
features. Tests also check second derivatives, float64 finite differences,
unequal splitting with unused outputs, shared concat inputs, invalid axes,
shape/device mismatches, noncompact arrays, and forbidden Tensor.numpy() calls
inside the execution path.

## CPU validation on this Mac

The compiled CPU extension was rebuilt from the modified C++ source, using the
same isolated pybind11 headers / Python 3.13 toolchain described in
[a1_normalization.md](a1_normalization.md). No global Python dependency or build
system source was changed.

```bash
cd needle_implementation
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=np PYTHONPATH=python python -m pytest tests/runtime tests/harness tests/diamond -q -p no:cacheprovider
# 186 passed, 1 skipped
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=nd PYTHONPATH=python python -m pytest tests/runtime tests/harness tests/diamond -q -p no:cacheprovider
# 213 passed, 4 skipped
```

The `nd` tests exercised both the NDArray NumPy device and compiled C++ CPU
kernels. The NumPy skip requires two NDArray devices; the four NDArray skips
are float64 finite-difference cases that run on the NumPy backend. New suite
alone: 22 passed, 1 skipped on `np`; 36 passed, 2 skipped on `nd`.
Ruff on new operators/tests/exporter, fixture integrity, and `git diff --check`
passed. No performance measurement or CUDA claim is made.

Regeneration and integrity commands, from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 .reference/diamond/venv/bin/python needle_implementation/tools/reference/export_trig_concat.py --out .reference/diamond/a1-trig-concat-new
python needle_implementation/tools/reference/verify_diamond.py docs/diamond/fixtures/a1_trig_concat
```

## Next

Implement nearest-neighbor upsampling and clamp/quantization in Needle. Then
verify attention and existing convolutions/embeddings before assembling blocks
and checking the first complete denoiser call. A1 remains in progress.
