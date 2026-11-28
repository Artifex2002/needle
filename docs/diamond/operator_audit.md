# DIAMOND operator audit after the CPU reference export

Evidence: [executed-path inventory](fixtures/inventory.md),
[full trace metadata](fixtures/inventory.json), and the pinned upstream source.
The Needle status column is based on source inspection, not completed DIAMOND
parity tests. A1 is complete only when each used operation has the required
forward/backward tests and reference comparisons.

| Required computation | Current Needle support | A1 action |
| --- | --- | --- |
| Conv 3x3 / 1x1 and stride-2 downsample | `nn/nn_conv.py`, `ops/ops_mathematic.py` | Verify padding, stride, bias, NCHW interface and HWIO weights against fixtures; do not assume existence implies parity. |
| Linear projection | `nn/nn_basic.py` | Load transposed `(in,out)` weights and verify bias broadcasting. |
| Action embedding | `nn/nn_sequence.py` | Verify `(B,T)` action ordering, supported index representation, and flattening to 256 features. Checkpoint embedding is `(4,64)`. |
| GroupNorm / adaptive GroupNorm | Implemented in `nn/nn_normalization.py`; CPU forward/backward reference checks pass | Initial A1 primitive gate passed; see [validation](a1_normalization.md). Integrate with actual DIAMOND blocks next. |
| SiLU | Implemented in `nn/nn_activations.py` using Needle ops; CPU forward/backward and extreme-input checks pass | Initial A1 primitive gate passed; see [validation](a1_normalization.md). |
| Fourier sin/cos | `ops.sin` / `ops.cos` implemented with native CPU kernels and autograd | CPU forward/backward and actual saved Fourier-buffer math verified; see [validation](a1_trig_concat.md). Model layer integration pending. |
| Channel concatenation | `ops.concatenate` and differentiable `split_sections` implemented | CPU variable-size/negative-axis concat and backward checked; see [validation](a1_trig_concat.md). |
| Nearest-neighbor 2x upsample | `ops.upsample_nearest2d` implemented with Needle reshape/broadcast | CPU exact outputs, gradients and second derivatives pass; see [image-op validation](a1_image.md). |
| Attention matmul | General batched matmul exists but loops over matrices; transformer helper uses broadcast/reduce | Establish correct shapes/gradients first. A4 profiles and implements a native batched kernel; no speed claim yet. |
| Softmax | Transformer has a four-dimensional helper; LogSoftmax/LogSumExp also exist | Audit/reuse compatible Needle math, verify the attention axis and gradients; do not use an external softmax. |
| Arithmetic, reductions, reshape/transpose/broadcast | Basic ops exist | Check exact broadcast semantics and derivatives used by this model. |
| Square root, reciprocal, log, powers | Existing arithmetic/power/log can express these | Verify EDM coefficient outputs, including sigma_offset_noise=0.3 adjustment. |
| Clamp + uint8 truncation + renormalization | `ops.clamp`, `ops.floor`, detached float32 `ops.quantize_uint8` implemented | CPU exact byte codes and normalized outputs match original wrapper across all bins/boundaries; see [image-op validation](a1_image.md). |
| Padding and slicing | Backend support and ops exist | Verify the model path; at 64x64 the U-Net's divisibility padding has zero extent. |
| Karras schedule, Euler, bounded history | Scalar/control logic plus Needle tensor math | Match saved schedules, states, unit normal initial noise, and action/history update order. |

GroupNorm/AdaGroupNorm, SiLU, sin/cos, and concatenation are implemented and
CPU-validated, as are nearest upsampling, clamp/floor and quantization. Next:
existing convolution/embedding/attention and EDM arithmetic audits; then blocks,
checkpoint-array loading, and one complete denoiser call. Existing operations
should receive model-specific parity checks as they are used.

The middle U-Net blocks execute `SelfAttention2d` even though all per-resolution
`attn_depths` entries are zero. The observed trace confirms attention is required.
Reference export itself added no model operations. Subsequent A1 work has implemented
GroupNorm/AdaGroupNorm, SiLU, sin/cos, concatenation, nearest upsampling, clamp,
floor and quantization. Existing-operator shape/gradient audits remain pending.
CUDA trig/floor source is present but unvalidated.
