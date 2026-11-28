# A1 progress: GroupNorm, AdaGroupNorm, SiLU

Implemented in Needle, without external framework imports:

- `nn.GroupNorm(num_groups, num_channels, eps=1e-5, affine=True)`: inputs
  `(N,C,...)`, population variance, per-sample/group statistics in train and eval,
  optional learned channel scale/bias. No running state.
- `nn.AdaGroupNorm(num_channels, cond_channels, num_groups=None, eps=1e-5)`:
  nonaffine GroupNorm plus a Needle Linear projection into scale and shift.
  Default groups are `max(1,C//32)`; output is `normalized*(1+scale)+shift`.
- `nn.SiLU()`: `x*sigmoid(x)` built from Needle ReLU, exp, division, and multiply.
  Its sigmoid ratio uses `exp(-relu(-x)) / (exp(-relu(-x))+exp(-relu(x)))`;
  exponential arguments are nonpositive, and at least one denominator term is 1
  for finite inputs. Extreme negative inputs therefore avoid exponential overflow.

The normalization code uses reshape, sum, broadcasting, arithmetic, and powers;
all gradients flow through Needle's existing autograd. Conditioning uses the
repository's own Linear layer. No NumPy conversion, host readback, external
normalization routine, or framework layer is used in these implementations.

## Reference and acceptance checks

`tools/reference/export_normalization.py` runs only in the isolated upstream
reference environment. Generic GroupNorm/SiLU use pinned PyTorch 2.4.1; adaptive
normalization uses the unmodified `models.blocks.AdaGroupNorm` from the pinned
DIAMOND source. Output fixtures and gradients are plain arrays under
`docs/diamond/fixtures/a1_normalization/` (12 cases, 104 arrays).

Tests require no PyTorch. They check forward values, input gradients, affine
weight/bias gradients, conditioning gradients, projection gradients, train/eval
consistency, and invalid shapes/configurations. Cases cover 2D/3D/4D inputs,
multiple group counts, affine disabled, constant/nearly constant data, and SiLU
inputs spanning -100 to 100. Additional checks establish sample independence,
zero-projection AdaGroupNorm equivalence, and constant GroupNorm's exact bias
output / zero weight gradient. Float64 finite differences independently check
GroupNorm and SiLU input gradients on the NumPy backend.

Ordinary float32 comparisons use `rtol=1e-4`, forward `atol=1e-5`, gradient
`atol=1e-4`. Constant and nearly constant cases use a float64 reference generated
from the same exact float32 inputs, with forward `atol=5e-5` and gradient
`atol=2e-4`. These stress-case bounds do not relax the ordinary cases.

Why the higher-precision stress oracle: for the constant input 3.25, Needle's
centered calculation returns the bias exactly and has zero affine-weight
gradient. The pinned float32 GroupNorm reference differs in output by about
4.01e-5; the float64 reference agrees with Needle to about 1e-13. On the nearly
constant case, Needle's NumPy-backed result differs from the float64 reference
by about 2.61e-5 in output and 8.04e-5 in weight gradient. These controlled
comparisons motivate an accuracy oracle instead of copying float32 roundoff.

## Validation performed on this Mac

All executions were CPU-only; no CUDA or performance benchmark was run.

```bash
cd needle_implementation
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=np PYTHONPATH=python python -m pytest tests/runtime tests/harness tests/diamond -q -p no:cacheprovider
# 164 passed
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=nd PYTHONPATH=python python -m pytest tests/runtime tests/harness tests/diamond -q -p no:cacheprovider
# 177 passed, 2 skipped
```

The `nd` run tested both the NDArray NumPy device and the repository's compiled
C++ CPU device. The two skips are float64 finite-difference tests (the NDArray
backend stores float32). New suite alone: 26 passed on `np`; 39 passed, 2 skipped
on `nd`. Ruff on changed implementation/tests/exporter and `git diff --check`
passed. Fixture integrity and the reference exporter source hash were verified.

The existing Makefile finds system Python 3.9 on this Mac, while the active
Needle environment uses Python 3.13. For this validation the unchanged C++ CPU
source was compiled directly with clang++ against Python 3.13 headers and
pybind11 2.13.6 headers installed under ignored `.reference/needle-build-deps/`.
No build-system source or global Python environment was changed. The generated
`.so` is ignored by Git. A standard CPU build in another environment can instead
use the existing Makefile with its Python selection configured appropriately.

Regenerate reference fixtures from the repository root (new output directory):

```bash
PYTHONDONTWRITEBYTECODE=1 .reference/diamond/venv/bin/python needle_implementation/tools/reference/export_normalization.py --out .reference/diamond/a1-normalization-new
python needle_implementation/tools/reference/verify_diamond.py docs/diamond/fixtures/a1_normalization
```

## Next

Subsequent A1 work implemented differentiable sin/cos and concatenation; see
[trig/concat validation](a1_trig_concat.md). A1 remains in progress. Next are
nearest upsampling and quantization. Then verify attention and existing convolutions/embeddings before
assembling DIAMOND blocks. No complete Needle denoiser parity or GPU claim is
made by these primitive tests.
