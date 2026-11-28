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
| GroupNorm / adaptive GroupNorm | No matching layer | Implement groups `max(1,C//32)`, eps 1e-5, optional affine, adaptive scale/shift. LayerNorm/BatchNorm are different operations. |
| SiLU | No dedicated layer identified | Implement from Needle operations or a from-scratch op; test derivative and numerical behavior. |
| Fourier sin/cos | No matching sin/cos ops identified | Implement both, preserve the saved `(1,128)` buffer and `2*pi` scaling. |
| Channel concatenation | Runtime has inference-only `concat_rows`; stack/split ops exist | Implement or compose a model-facing differentiable concat; include backward. |
| Nearest-neighbor 2x upsample | No matching model op | Implement exact index replication and backward sum over replicated cells. |
| Attention matmul | General batched matmul exists but loops over matrices; transformer helper uses broadcast/reduce | Establish correct shapes/gradients first. A4 profiles and implements a native batched kernel; no speed claim yet. |
| Softmax | Transformer has a four-dimensional helper; LogSoftmax/LogSumExp also exist | Audit/reuse compatible Needle math, verify the attention axis and gradients; do not use an external softmax. |
| Arithmetic, reductions, reshape/transpose/broadcast | Basic ops exist | Check exact broadcast semantics and derivatives used by this model. |
| Square root, reciprocal, log, powers | Existing arithmetic/power/log can express these | Verify EDM coefficient outputs, including sigma_offset_noise=0.3 adjustment. |
| Clamp + uint8 truncation + renormalization | No matching quantization op identified | Reproduce reference operation order; preserve nonnegative truncation, not rounding-to-nearest. This inference wrapper does not require a differentiable uint8 cast. |
| Padding and slicing | Backend support and ops exist | Verify the model path; at 64x64 the U-Net's divisibility padding has zero extent. |
| Karras schedule, Euler, bounded history | Scalar/control logic plus Needle tensor math | Match saved schedules, states, unit normal initial noise, and action/history update order. |

Recommended implementation order: GroupNorm/AdaGroupNorm and SiLU; sin/cos and
concat; nearest upsample and quantization; attention compatibility; then blocks,
checkpoint-array loading, and one complete denoiser call. Existing operations
should receive model-specific parity checks as they are used.

The middle U-Net blocks execute `SelfAttention2d` even though all per-resolution
`attn_depths` entries are zero. The observed trace confirms attention is required.
None of these missing operations has been implemented as part of reference export.
