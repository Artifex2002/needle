# A2: Needle DIAMOND denoiser, checkpoint loader and early graph checkpoint

## Implemented computation

`needle.models.diamond` implements the pinned Atari observation denoiser with
our own Needle modules/operators: Fourier features, categorical action embedding,
conditioning MLP, adaptive residual blocks, normalized-residual self-attention,
down/up blocks, U-Net skip routing, output normalization, EDM scaling and
uint8-grid quantization. No PyTorch/TensorFlow/model wrapper is imported by the
implementation. The authoritative source remains `eloialonso/diamond` commit
`5bcd1599755b4f2fae8e5e079e02f0728e174965`.

`load_weights` consumes the existing `weights.needle.npz` export: HWIO convolution
weights, (in,out) Linear weights, and identity-layout embedding/normalization
vectors. It checks every key, shape, float32 dtype and finite value before
mutating the model, and optionally verifies each array against the export
manifest. All **235 parameters plus the saved Fourier buffer** are loaded.
Missing/extra keys, wrong layouts/shapes/dtypes, NaNs and altered same-shape
weights are covered by negative tests. Framework checkpoint deserialization is
confined to reference tooling.

The model's categorical action path uses a four-label device-resident codebook
and Needle's own equality/matmul operations. `validate_actions` checks host IDs
once before ingestion; model forward does no index-to-host readback. The generic
legacy `nn.Embedding` is unchanged. Shared scalar sigma is explicitly broadcast
across batch rows; per-row sigma is also supported and tested.

This implementation targets float32 checkpoint-backed observation inference at
64x64 (other configured image sizes must be divisible by the U-Net downsampling
factor). The original arbitrary bottom/right padding/cropping path is not yet
implemented. Reward/end prediction, learned policy, training-loss API and exact
reference training initialization are outside this package. Weights must be
loaded before calling the denoiser; the Fourier buffer is never regenerated.

## High-resolution normalization accuracy fix

The first native CPU trace exposed a long-reduction error in GroupNorm. On the
identical original first-block inputs, native float32 variance differed from a
float64 diagnostic by roughly 4.7e-6; adaptive normalization output differed by
2.42e-4. The conditioning projection differed by only 4.77e-7, isolating the
normalization path. Keeping channel/spatial axes separate for reductions computes
the same population statistics while avoiding a single 131072-element float32
sum. The identical-input adaptive output error becomes **2.38e-6**. The preserved
fixture in `fixtures/a2_normalization/` fails the old implementation's original
`rtol=1e-4, atol=1e-5` check and passes the new one. Existing value/gradient and
finite-difference checks continue passing. The global backend reduction kernel
was not changed. No performance improvement is claimed.

## Full-call and block precision gates

All runs use fixed supplied inputs/actions, saved checkpoint buffers, CPU-only
execution and no autograd. Whole-forward guards prohibit Tensor.numpy and
NDArray.numpy calls. Batch-1 tracing captures the same 82 named block outputs
as the original oracle; arrays are copied to the host only after execution.

The final raw-output gate is unchanged: `rtol=1e-4, atol=1e-5` against the
original float32 reference. Current results:

| Backend / batch | Raw max absolute error | Raw gate | Quantized pixels differing | Largest bin difference |
| --- | ---: | --- | ---: | ---: |
| Compiled C++ CPU / 1 | 1.0788441e-5 | pass | 1 / 12288 | 1 |
| Compiled C++ CPU / 2 | 9.0599060e-6 | pass | 0 / 24576 | 0 |
| NumPy / 1 | 9.4473362e-6 | pass | 1 / 12288 | 1 |

This is numerical parity for these raw-output fixtures, **not bitwise identity
of every quantized pixel**. The one batch-1 bin-boundary difference is recorded,
not hidden; frame/rollout acceptance still needs to be assessed in A3.

A separate reference-only experiment reruns the original unmodified network in
float32 and float64, promoting the exact same float32 inputs/weights for the
latter. It reproduces the original float32 block fixtures bit-for-bit. The
reference itself misses the initial pointwise block tolerance in **9 blocks**.
Needle's full float32 trace misses that initial strict check in 17 blocks, even
though the final raw-output gate passes. Those diagnostics remain in the reports.

For deep block traces, a second, explicitly precision-calibrated check compares
to the independent float64 oracle with `rtol=1e-4` and per-block absolute budget
`1e-5 + max(abs(reference_float32 - reference_float64))`. All 82 block checks
pass for both tested batch-1 backends. This budget is derived only from reference
self-error, not fitted to Needle outputs. It is specific to this CPU fixture;
it is not a general GPU/rollout error allowance. Raw-output tolerances and the
independent same-input normalization regression remain unchanged.

See [reference precision measurements](reference_precision.a2.json),
[native batch 1](results/a2/native_b1.json), [native batch 2](results/a2/native_b2.json),
and [NumPy batch 1](results/a2/numpy_b1.json). Large output/block arrays remain in
the ignored local `.reference/diamond/` cache.

## Early runtime checkpoint

`DiamondDenoiserModel` and `DenoiseComponent` wrap one loaded denoiser as a single
stateless Graph/Walk node. Host shape/category/history-range checks happen at
input processing; forward remains tensor-only. Weights are shared, built once,
and frozen by the existing ComponentStore. No request history is hidden in the
model and no engine/interpreter/scheduler changes were needed.

For the actual saved checkpoint, **SerialExecutor output is bit-identical to
standalone Needle output** on both tested batch-1 backends. Tiny-model tests
also exercise the adapter on both NDArray devices. This satisfies the early
one-call integration checkpoint in plan.md; it is not the full nested-loop
rollout adapter or Stage 7 completion.

## Reproduce on this Mac

Use the existing pinned source/checkpoint and CPU reference environment first:

```bash
PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled .reference/diamond/venv/bin/python needle_implementation/tools/reference/export_a2_reference.py
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=nd PYTHONPATH=needle_implementation/python python needle_implementation/tools/diamond_parity.py --device cpu --batch 1 --blocks --out .reference/diamond/a2-native-new
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=nd PYTHONPATH=needle_implementation/python python needle_implementation/tools/diamond_parity.py --device cpu --batch 2 --out .reference/diamond/a2-native-b2-new
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=np PYTHONPATH=needle_implementation/python python needle_implementation/tools/diamond_parity.py --batch 1 --blocks --out .reference/diamond/a2-numpy-new
```

Export/parity output directories must be new to preserve evidence. Reuse an
existing verified `.reference/diamond/a2-reference` oracle rather than rerunning
its export into the same directory. `diamond_parity.py` imports no external ML
framework and intentionally offers CPU devices only. Its tracing/readback checks
are correctness instrumentation, not benchmark timing.

## Next

A2 is implemented for the pinned observation-denoiser configuration. A3 has its
first denoiser-call and early graph checkpoints; next implement the handwritten
three-step Euler frame sampler and a short supplied-action/noise rollout. Keep
histories fixed inside a frame and advance them only at frame boundaries. Then
validate mixed batch behavior before full runtime-loop integration and benchmarks.
CUDA remains uncompiled/unexecuted; notify the user and supply a Colab notebook
before GPU experiments. No throughput, latency, rollout-quality or GPU result
is claimed here.
