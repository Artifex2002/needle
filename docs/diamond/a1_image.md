# A1 progress: nearest upsampling, clamp, floor, and uint8-grid quantization

## Needle implementation

`ops_image.py` adds four public functions using Needle's own tensor/backend code:

- `ops.upsample_nearest2d(x, scale_factor=2)` accepts nonempty NCHW input and
  positive integer scale or `(height_scale, width_scale)`. It reshapes to
  `(N,C,H,1,W,1)`, broadcasts the inserted dimensions, and reshapes back. Its
  backward sums gradients over replicated pixels through Needle BroadcastTo.
  Fractional resizing and arbitrary target sizes are outside this primitive.
- `ops.clamp(x, min_value, max_value)` uses backend maximum primitives and
  inclusive-bound gradient masks, matching the reference convention at endpoints.
  Bounds must be ordered real scalars, excluding NaN/bools. No host readback is used.
- `ops.floor(x)` has a zero derivative. Native C++ CPU floor and NDArray NumPy
  primitives are implemented, with NDArray methods and functional wrappers.
- `ops.quantize_uint8(x)` accepts finite float32 normalized image values,
  clamps to [-1,1], adds 1, divides by 2, multiplies by 255, truncates, divides
  by 255, multiplies by 2, and subtracts 1. Clamp makes the codes nonnegative,
  so floor implements uint8 truncation. Codes are exactly represented in float
  storage; no external cast, integer-storage subsystem, or host copy is required.
  Input and output are detached, matching DIAMOND's inference wrapper. There is
  no straight-through estimator. Float64 input is rejected to avoid silently
  differing from the reference's post-byte-cast float32 output contract.

A CUDA floor kernel and binding were added with the existing unary macro.
CUDA source is uncompiled/unexecuted. No CUDA experiment or benchmark was run.
GPU work requires notifying the user first and supplying a Colab notebook.

## Reference and tests

`tools/reference/export_image_ops.py` uses the separate CPU reference environment
(torch 2.4.1, NumPy 1.26.0, pinned DIAMOND source). Quantization fixtures execute
the original `Denoiser.wrap_model_output` with unit skip / zero output scaling,
which isolates its unmodified quantization expression. Other fixtures use CPU
nearest interpolation, clamp, and floor. No framework is imported by Needle's
implementation or the plain-array tests.

Fixtures: 11 cases / 42 arrays in `docs/diamond/fixtures/a1_image/`. Coverage:

- Square/unequal integer scales, identity scale, singleton spatial input,
  transposed inputs, forward replication and input gradients.
- Clamp endpoints, asymmetric bounds and equal bounds; signed floor and its
  zero gradient.
- All 256 uint8 codes, values immediately above/below bin thresholds, half-bin
  inputs distinguishing truncation from rounding, and saturated/random inputs.
- Exact reference output equality, including normalized quantized floats and
  byte-code equality. No tolerance widening was needed for quantization.
- Upsample/clamp second derivatives and independent float64 finite differences.
- No retained graph from quantization; invalid scales/bounds/rank/dtype rejected.
- Noncompact execution with both Tensor.numpy and NDArray.numpy disabled during
  the forward/backward path, checking that these operations stay on the device.

Non-quantized gradient comparisons use `rtol=1e-6, atol=1e-6`. Higher-precision
finite differences are restricted to the NumPy backend, which supports float64.

## CPU validation on this Mac

The C++ CPU extension was rebuilt against the active Python 3.13 environment,
using the same ignored pybind11 header cache described in a1_normalization.md.

```bash
cd needle_implementation
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=np PYTHONPATH=python python -m pytest tests/runtime tests/harness tests/diamond -q -p no:cacheprovider
# 215 passed, 1 skipped
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=nd PYTHONPATH=python python -m pytest tests/runtime tests/harness tests/diamond -q -p no:cacheprovider
# 253 passed, 7 skipped
```

The NDArray run exercised both its NumPy device and compiled C++ CPU device.
Expected skips concern float64-only checks and separate-device requirements,
not silently untested CUDA cases. New suite alone: 29 passed on `np`;
40 passed / 3 skipped on `nd`. Ruff, fixture integrity and `git diff --check`
passed. No performance result or full Needle denoiser parity is claimed.

Regenerate/verify from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 .reference/diamond/venv/bin/python needle_implementation/tools/reference/export_image_ops.py --out .reference/diamond/a1-image-new
python needle_implementation/tools/reference/verify_diamond.py docs/diamond/fixtures/a1_image
```

## Next

The normalization/activation, trig/concat, and image-operator batches now have
CPU implementations/reference checks. A1 remains open until the actual DIAMOND uses of existing convolution,
linear/embedding, attention/softmax, layout/broadcasting, and EDM coefficient
arithmetic have been verified. Then assemble blocks/U-Net and load exported
checkpoint arrays (A2), aiming first for one complete denoiser call (A3).
