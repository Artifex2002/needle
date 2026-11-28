# A1 CPU audit: DIAMOND convolution, conditioning, attention and EDM

## Authoritative reference

The reference is https://github.com/eloialonso/diamond, pinned to commit
`5bcd1599755b4f2fae8e5e079e02f0728e174965`. The clean local checkout is
`.reference/diamond/upstream`; checkpoint/config pins remain in
`reference.lock.json`. Implementation code remains our own Needle. The upstream
PyTorch modules run only in the isolated reference exporter, never as Needle
implementation wrappers.

`tools/reference/export_existing_ops.py` exports 14 cases / 145 plain arrays
under `docs/diamond/fixtures/a1_existing/`. Checks use actual Breakout checkpoint
weights, not zero-initialized projection weights that could hide errors.

## Audited paths

- 15-channel input convolution at 64x64, batch-2 input/output convolutions,
  1x1 QKV projection, stride-2 downsampling, and an odd-size stride-2 edge case.
  Weight layout conversion is OIHW -> HWIO. Values and input/weight/bias gradients
  are checked.
- Action embedding for batch sizes 1 and 2: valid IDs 0..3, repeated IDs, flattening
  four 64-dimensional embeddings into 256 features, and accumulated weight grads.
- Saved 256 -> 256 -> 256 conditioning projection with SiLU, checking inputs,
  both Linear weights and biases, and outputs.
- Full 64-channel, 8-head, 8x8 middle self-attention for batches 1 and 2, using
  saved norm/QKV/output weights. Checks cover normalized input, packed QKV,
  Q/K/V layout, logits, softmax probabilities, output, and all parameter/input grads.
  The upstream residual adds the normalized input. Middle attention executes
  even when the config's per-resolution `attn_depths` entries are zero.
- Actual upstream EDM `compute_conditioners` on scalar sigma and per-row
  `[0,0.002,0.15,5]`: offset-noise adjustment, c_in/c_out/c_skip/c_noise,
  broadcast shapes, and sigma gradients. Needle reciprocal powers express the
  same equations; checks use float32 tolerances, not a bitwise-equivalence claim.

The attention replay is a test composition of Needle operators. A production
model package, U-Net and checkpoint-array loader still need to be built in A2.
Native batched matmul optimization remains A4; this audit uses existing math.

## Bugs found and fixed

1. **Odd stride-2 convolution gradients.** Before the fix, the 7x7 case returned
   an 8x8 input gradient. `Dilate` appends stride-1 trailing zeros; convolution's
   backward now crops the expanded gradient to
   `input_size + 2*padding - kernel_size + 1` per spatial axis before calculating
   either gradient. The 7x7 reference test fails without the crop and passes
   afterwards. Even-size target cases and the existing convolution regressions
   also pass. The forward convolution path is unchanged.
2. **NumPy scalar recognition.** Scalar EDM intermediates become `numpy.float32`
   values; `_is_np` recognized arrays only, so reshape preparation tried their
   nonexistent `.compact()`. Recognizing `numpy.generic` fixes the actual scalar
   coefficient path. NDArray paths retain their existing behavior.
3. **Scalar fixture metadata.** `ascontiguousarray` turns a scalar into a length-1
   array. The manifest helper now records shape/dtype from `asarray` and only
   compacts the bytes used for hashing. A negative test distinguishes scalar
   shape `[]` from vector shape `[1]`. Existing fixture sets still verify.

The legacy convolution test module needed two reference-harness adjustments:
its optional `mugrade` import now lives in the grading submission helper, and
PyTorch reference operands are made contiguous to avoid its CPU
`slow_conv2d: grad_weight must be contiguous` error. These changes don't alter
Needle's model calculations or skip the convolution checks.

## Long-reduction accuracy check

At one element of the 64x64 input convolution's weight gradient:

| Calculation | Value |
| --- | ---: |
| Needle NumPy float32 | -0.2557220459 |
| PyTorch 2.4.1 float32 | -0.2555933297 |
| PyTorch float64, identical input values | -0.2557168973 |

The two float32 values miss the original pairwise tolerance narrowly. Each
passes against the float64 oracle at the original `rtol=1e-4, atol=1e-4`.
The export therefore includes a high-precision weight-gradient oracle only for
this long (4096-position) reduction. Other outputs/gradients keep the float32
reference and original tolerances; there is no global tolerance widening.

## Validation

CPU-only on this Mac. New audit alone: 14 passed on `np`; 28 passed on `nd`
(NumPy device and compiled C++ CPU device).

```bash
cd needle_implementation
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=np PYTHONPATH=python python -m pytest tests/runtime tests/harness tests/diamond -q -p no:cacheprovider
# 229 passed, 1 skipped
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=nd PYTHONPATH=python python -m pytest tests/runtime tests/harness tests/diamond -q -p no:cacheprovider
# 281 passed, 7 skipped
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=nd PYTHONPATH=python python -m pytest tests/hw4/test_conv.py -q -p no:cacheprovider -k '(nn_conv or op_conv) and not device1'
# 46 passed, 139 deselected; only CPU cases selected
```

Pinned fixtures use torch 2.4.1. The legacy regression selection used the existing
local torch 2.7.1 CPU install. Four fixture integrity tests pass, including scalar
shape validation; all committed fixture directories verify. Ruff on new audit
and modified fixture-tool files and `git diff --check` pass. Full-repository Ruff
compliance and a full legacy hw4 test run are not claimed.

Regeneration/verification from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled .reference/diamond/venv/bin/python needle_implementation/tools/reference/export_existing_ops.py --out .reference/diamond/a1-existing-new
python needle_implementation/tools/reference/verify_diamond.py docs/diamond/fixtures/a1_existing
python -m unittest discover -s needle_implementation/tools/reference -p 'test_*.py' -v
```

## Remaining integration work

The covered A1 CPU numerical gate is satisfied for this pinned architecture.
Next is A2: package Fourier/conditioning, residual/attention, down/up blocks and
U-Net in Needle; load framework-independent checkpoint arrays; compare per-block
outputs and then the first complete denoiser call. Full-frame/rollout parity and
runtime integration remain later gates.

The existing Embedding forward calls `init.one_hot`, which reads `indices.numpy()`.
A CPU diagnostic observed one Tensor.numpy call for a flattened four-action
input. Its numerical parity is verified here; its host readback remains to be
removed or moved to ingestion before GPU execution/capture. No performance or
GPU result is implied. All CUDA experiments require advance notice and a
user-run Colab notebook, as recorded in AGENTS.md.
