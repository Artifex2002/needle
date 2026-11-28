# DIAMOND operator audit after the CPU reference export

Evidence: [executed-path inventory](fixtures/inventory.md),
[full trace metadata](fixtures/inventory.json), and the pinned upstream source.
The listed paths now have CPU reference checks for the pinned architecture; see
[existing-operator audit](a1_existing_ops.md). This is an operator-level numerical
gate. Full Needle DIAMOND denoiser/frame/rollout parity remains pending.

| Required computation | Current Needle support | A1 action |
| --- | --- | --- |
| Conv 3x3 / 1x1 and stride-2 downsample | `nn/nn_conv.py`, `ops/ops_mathematic.py` | CPU checkpoint-backed forward/input/weight/bias checks pass, including 64x64 input and odd stride-2 regression fix; see [audit](a1_existing_ops.md). |
| Linear projection | `nn/nn_basic.py` | CPU saved conditioning MLP outputs and all parameter/input gradients pass with transposed `(in,out)` weights. |
| Action embedding | `nn/nn_sequence.py` | CPU values/weight gradients pass for valid IDs 0..3 and flattening to 256 features. The DIAMOND-specific lookup now stays on-device; generic legacy Embedding is unchanged. See [A2](a2_model.md). |
| GroupNorm / adaptive GroupNorm | Implemented in `nn/nn_normalization.py`; CPU forward/backward reference checks pass | Initial A1 primitive gate passed; see [validation](a1_normalization.md). Integrated in the Needle blocks; see [A2 results](a2_model.md). |
| SiLU | Implemented in `nn/nn_activations.py` using Needle ops; CPU forward/backward and extreme-input checks pass | Initial A1 primitive gate passed; see [validation](a1_normalization.md). |
| Fourier sin/cos | `ops.sin` / `ops.cos` implemented with native CPU kernels and autograd | CPU forward/backward and actual saved Fourier-buffer math verified; see [validation](a1_trig_concat.md). Integrated in A2; see [model results](a2_model.md). |
| Channel concatenation | `ops.concatenate` and differentiable `split_sections` implemented | CPU variable-size/negative-axis concat and backward checked; see [validation](a1_trig_concat.md). |
| Nearest-neighbor 2x upsample | `ops.upsample_nearest2d` implemented with Needle reshape/broadcast | CPU exact outputs, gradients and second derivatives pass; see [image-op validation](a1_image.md). |
| Attention matmul | General batched matmul exists but loops over matrices; transformer helper uses broadcast/reduce | CPU checkpoint attention Q/K/V/logits/probabilities/output/all gradients pass. Native batched-kernel performance work remains A4. |
| Softmax | Transformer has a four-dimensional helper; LogSoftmax/LogSumExp also exist | Existing 4D Needle softmax helper matches the actual middle-attention path and gradients; no external softmax is used by the implementation. |
| Arithmetic, reductions, reshape/transpose/broadcast | Basic ops exist | Covered CPU convolution/conditioning/attention/EDM paths pass; full-model accumulation is checked in A2/A3. |
| Square root, reciprocal, log, powers | Existing arithmetic/power/log can express these | CPU scalar/per-row EDM coefficients, shapes and sigma gradients pass, including sigma_offset_noise=0.3. |
| Clamp + uint8 truncation + renormalization | `ops.clamp`, `ops.floor`, detached float32 `ops.quantize_uint8` implemented | CPU exact byte codes and normalized outputs match original wrapper across all bins/boundaries; see [image-op validation](a1_image.md). |
| Padding and slicing | Backend support and ops exist | Convolution padding and gradient crops are CPU-tested. At 64x64 the U-Net divisibility pad has zero extent; full-model routing follows in A2. |
| Karras schedule, Euler, bounded history | Scalar/control logic plus Needle tensor math | Match saved schedules, states, unit normal initial noise, and action/history update order. |

GroupNorm/AdaGroupNorm, SiLU, sin/cos, and concatenation are implemented and
CPU-validated, as are nearest upsampling, clamp/floor and quantization. Next:
full-frame and short-rollout sampling (A3), following completed A2 assembly/loading
and first-call checks. Existing operations
should receive model-specific parity checks as they are used.

The middle U-Net blocks execute `SelfAttention2d` even though all per-resolution
`attn_depths` entries are zero. The observed trace confirms attention is required.
Reference export itself added no model operations. Subsequent A1 work has implemented
GroupNorm/AdaGroupNorm, SiLU, sin/cos, concatenation, nearest upsampling, clamp,
floor and quantization. Covered existing-operator shape/gradient audits now pass.
A2 is now implemented with documented CPU precision gates; see [results](a2_model.md).
The next gate is one full frame and short rollout (A3).
CUDA trig/floor source is present but unvalidated.
