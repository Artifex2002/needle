# DIAMOND executed-path inventory

Generated from the pinned, unmodified upstream Breakout denoiser on CPU.
Module hooks and ATen dispatch observe one batch-1 denoiser call.
Training, preprocessing, reward/end, and policy paths are outside this trace.

## Executed module types

| Type | Instances called | Total calls |
| --- | ---: | ---: |
| AdaGroupNorm | 44 | 44 |
| Conv2d | 68 | 68 |
| Downsample | 3 | 3 |
| Embedding | 1 | 1 |
| Flatten | 1 | 1 |
| FourierFeatures | 1 | 1 |
| GroupNorm | 6 | 6 |
| Identity | 32 | 32 |
| InnerModel | 1 | 1 |
| Linear | 46 | 46 |
| ResBlock | 22 | 22 |
| ResBlocks | 9 | 9 |
| SelfAttention2d | 2 | 2 |
| Sequential | 2 | 2 |
| SiLU | 1 | 1 |
| UNet | 1 | 1 |
| Upsample | 3 | 3 |

## Executed tensor operations

These include functional calls missed by module hooks. View/copy/allocation
operations are included; not every ATen op requires a distinct Needle kernel.

| ATen operation | Calls | Example input shapes |
| --- | ---: | --- |
| `aten.add.Tensor` | 118 | `[[1]]` |
| `aten.alias.default` | 1 | `[[1, 64, 64, 64]]` |
| `aten.cat.default` | 14 | `[[1, 128], [1, 128]]` |
| `aten.chunk.default` | 46 | `[[1, 128, 1, 1]]` |
| `aten.clamp.default` | 1 | `[[1, 3, 64, 64]]` |
| `aten.contiguous.default` | 2 | `[[1, 24, 64, 8]]` |
| `aten.conv2d.default` | 68 | `[[1, 15, 64, 64], [64, 15, 3, 3], [64]]` |
| `aten.cos.default` | 1 | `[[1, 128]]` |
| `aten.div.Tensor` | 6 | `[[1]]` |
| `aten.embedding.default` | 1 | `[[4, 64], [1, 4]]` |
| `aten.flatten.using_ints` | 1 | `[[1, 4, 64]]` |
| `aten.group_norm.default` | 47 | `[[1, 64, 64, 64]]` |
| `aten.lift_fresh.default` | 3 | `[[1, 3, 64, 64]]` |
| `aten.linear.default` | 46 | `[[1, 256], [256, 256], [256]]` |
| `aten.log.default` | 1 | `[[1]]` |
| `aten.matmul.default` | 5 | `[[1, 1], [1, 128]]` |
| `aten.mul.Tensor` | 53 | `[[1]]` |
| `aten.pad.default` | 1 | `[[1, 64, 64, 64]]` |
| `aten.pow.Tensor_Scalar` | 3 | `[[1]]` |
| `aten.reciprocal.default` | 2 | `[[1]]` |
| `aten.reshape.default` | 7 | `[[1, 4, 3, 64, 64]]` |
| `aten.silu.default` | 46 | `[[1, 256]]` |
| `aten.sin.default` | 1 | `[[1, 128]]` |
| `aten.slice.Tensor` | 88 | `[[1, 128]]` |
| `aten.softmax.int` | 2 | `[[1, 8, 64, 64]]` |
| `aten.sqrt.default` | 3 | `[[1]]` |
| `aten.sub.Tensor` | 1 | `[[1, 3, 64, 64]]` |
| `aten.to.dtype` | 1 | `[[1, 3, 64, 64]]` |
| `aten.transpose.int` | 6 | `[[1, 24, 8, 64]]` |
| `aten.unsqueeze.default` | 89 | `[[1]]` |
| `aten.upsample_nearest2d.vec` | 3 | `[[1, 64, 8, 8]]` |
| `aten.view.default` | 2 | `[[1, 192, 8, 8]]` |

## Full three-step sampler tensor operations

Recorded separately with the first saved frame-noise array supplied.
Module hooks have been removed. RNG generation is intentionally excluded.

| ATen operation | Calls | Example input shapes |
| --- | ---: | --- |
| `aten.add.Tensor` | 357 | `[[]]` |
| `aten.alias.default` | 3 | `[[1, 64, 64, 64]]` |
| `aten.cat.default` | 42 | `[[1, 128], [1, 128]]` |
| `aten.chunk.default` | 138 | `[[1, 128, 1, 1]]` |
| `aten.clamp.default` | 3 | `[[1, 3, 64, 64]]` |
| `aten.contiguous.default` | 6 | `[[1, 24, 64, 8]]` |
| `aten.conv2d.default` | 204 | `[[1, 15, 64, 64], [64, 15, 3, 3], [64]]` |
| `aten.cos.default` | 3 | `[[1, 128]]` |
| `aten.div.Tensor` | 21 | `[[]]` |
| `aten.embedding.default` | 3 | `[[4, 64], [1, 4]]` |
| `aten.flatten.using_ints` | 3 | `[[1, 4, 64]]` |
| `aten.ge.Scalar` | 3 | `[[]]` |
| `aten.group_norm.default` | 141 | `[[1, 64, 64, 64]]` |
| `aten.is_nonzero.default` | 6 | `[[]]` |
| `aten.le.Scalar` | 3 | `[[]]` |
| `aten.linear.default` | 138 | `[[1, 256], [256, 256], [256]]` |
| `aten.log.default` | 3 | `[[]]` |
| `aten.matmul.default` | 15 | `[[1, 1], [1, 128]]` |
| `aten.mul.Tensor` | 165 | `[[]]` |
| `aten.ones.default` | 1 | `[]` |
| `aten.pad.default` | 3 | `[[1, 64, 64, 64]]` |
| `aten.pow.Tensor_Scalar` | 9 | `[[]]` |
| `aten.reciprocal.default` | 6 | `[[]]` |
| `aten.reshape.default` | 19 | `[[1, 4, 3, 64, 64]]` |
| `aten.silu.default` | 138 | `[[1, 256]]` |
| `aten.sin.default` | 3 | `[[1, 128]]` |
| `aten.slice.Tensor` | 266 | `[[4]]` |
| `aten.softmax.int` | 6 | `[[1, 8, 64, 64]]` |
| `aten.sqrt.default` | 9 | `[[]]` |
| `aten.sub.Tensor` | 9 | `[[1, 3, 64, 64]]` |
| `aten.to.dtype` | 3 | `[[1, 3, 64, 64]]` |
| `aten.transpose.int` | 18 | `[[1, 24, 8, 64]]` |
| `aten.unbind.int` | 2 | `[[3]]` |
| `aten.unsqueeze.default` | 267 | `[[1]]` |
| `aten.upsample_nearest2d.vec` | 9 | `[[1, 64, 8, 8]]` |
| `aten.view.default` | 6 | `[[1, 192, 8, 8]]` |

## Checkpoint parameter and buffer mapping

Names are relative to `denoiser.`. The full agent checkpoint is filtered
to that prefix and loaded with strict key/shape checking.

| Name | Kind | Reference shape | Needle shape | Conversion |
| --- | --- | --- | --- | --- |
| `inner_model.noise_emb.weight` | buffer | `[1, 128]` | `[1, 128]` | identity |
| `inner_model.act_emb.0.weight` | parameter | `[4, 64]` | `[4, 64]` | identity |
| `inner_model.cond_proj.0.weight` | parameter | `[256, 256]` | `[256, 256]` | out,in -> in,out; transpose(1,0) |
| `inner_model.cond_proj.0.bias` | parameter | `[256]` | `[256]` | identity |
| `inner_model.cond_proj.2.weight` | parameter | `[256, 256]` | `[256, 256]` | out,in -> in,out; transpose(1,0) |
| `inner_model.cond_proj.2.bias` | parameter | `[256]` | `[256]` | identity |
| `inner_model.conv_in.weight` | parameter | `[64, 15, 3, 3]` | `[3, 3, 15, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.conv_in.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.d_blocks.0.resblocks.0.norm1.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.d_blocks.0.resblocks.0.norm1.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.d_blocks.0.resblocks.0.conv1.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.d_blocks.0.resblocks.0.conv1.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.d_blocks.0.resblocks.0.norm2.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.d_blocks.0.resblocks.0.norm2.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.d_blocks.0.resblocks.0.conv2.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.d_blocks.0.resblocks.0.conv2.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.d_blocks.0.resblocks.1.norm1.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.d_blocks.0.resblocks.1.norm1.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.d_blocks.0.resblocks.1.conv1.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.d_blocks.0.resblocks.1.conv1.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.d_blocks.0.resblocks.1.norm2.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.d_blocks.0.resblocks.1.norm2.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.d_blocks.0.resblocks.1.conv2.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.d_blocks.0.resblocks.1.conv2.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.d_blocks.1.resblocks.0.norm1.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.d_blocks.1.resblocks.0.norm1.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.d_blocks.1.resblocks.0.conv1.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.d_blocks.1.resblocks.0.conv1.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.d_blocks.1.resblocks.0.norm2.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.d_blocks.1.resblocks.0.norm2.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.d_blocks.1.resblocks.0.conv2.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.d_blocks.1.resblocks.0.conv2.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.d_blocks.1.resblocks.1.norm1.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.d_blocks.1.resblocks.1.norm1.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.d_blocks.1.resblocks.1.conv1.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.d_blocks.1.resblocks.1.conv1.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.d_blocks.1.resblocks.1.norm2.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.d_blocks.1.resblocks.1.norm2.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.d_blocks.1.resblocks.1.conv2.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.d_blocks.1.resblocks.1.conv2.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.d_blocks.2.resblocks.0.norm1.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.d_blocks.2.resblocks.0.norm1.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.d_blocks.2.resblocks.0.conv1.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.d_blocks.2.resblocks.0.conv1.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.d_blocks.2.resblocks.0.norm2.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.d_blocks.2.resblocks.0.norm2.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.d_blocks.2.resblocks.0.conv2.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.d_blocks.2.resblocks.0.conv2.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.d_blocks.2.resblocks.1.norm1.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.d_blocks.2.resblocks.1.norm1.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.d_blocks.2.resblocks.1.conv1.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.d_blocks.2.resblocks.1.conv1.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.d_blocks.2.resblocks.1.norm2.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.d_blocks.2.resblocks.1.norm2.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.d_blocks.2.resblocks.1.conv2.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.d_blocks.2.resblocks.1.conv2.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.d_blocks.3.resblocks.0.norm1.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.d_blocks.3.resblocks.0.norm1.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.d_blocks.3.resblocks.0.conv1.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.d_blocks.3.resblocks.0.conv1.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.d_blocks.3.resblocks.0.norm2.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.d_blocks.3.resblocks.0.norm2.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.d_blocks.3.resblocks.0.conv2.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.d_blocks.3.resblocks.0.conv2.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.d_blocks.3.resblocks.1.norm1.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.d_blocks.3.resblocks.1.norm1.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.d_blocks.3.resblocks.1.conv1.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.d_blocks.3.resblocks.1.conv1.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.d_blocks.3.resblocks.1.norm2.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.d_blocks.3.resblocks.1.norm2.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.d_blocks.3.resblocks.1.conv2.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.d_blocks.3.resblocks.1.conv2.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.0.resblocks.0.proj.weight` | parameter | `[64, 128, 1, 1]` | `[1, 1, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.0.resblocks.0.proj.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.0.resblocks.0.norm1.linear.weight` | parameter | `[256, 256]` | `[256, 256]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.0.resblocks.0.norm1.linear.bias` | parameter | `[256]` | `[256]` | identity |
| `inner_model.unet.u_blocks.0.resblocks.0.conv1.weight` | parameter | `[64, 128, 3, 3]` | `[3, 3, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.0.resblocks.0.conv1.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.0.resblocks.0.norm2.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.0.resblocks.0.norm2.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.u_blocks.0.resblocks.0.conv2.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.0.resblocks.0.conv2.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.0.resblocks.1.proj.weight` | parameter | `[64, 128, 1, 1]` | `[1, 1, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.0.resblocks.1.proj.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.0.resblocks.1.norm1.linear.weight` | parameter | `[256, 256]` | `[256, 256]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.0.resblocks.1.norm1.linear.bias` | parameter | `[256]` | `[256]` | identity |
| `inner_model.unet.u_blocks.0.resblocks.1.conv1.weight` | parameter | `[64, 128, 3, 3]` | `[3, 3, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.0.resblocks.1.conv1.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.0.resblocks.1.norm2.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.0.resblocks.1.norm2.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.u_blocks.0.resblocks.1.conv2.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.0.resblocks.1.conv2.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.0.resblocks.2.proj.weight` | parameter | `[64, 128, 1, 1]` | `[1, 1, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.0.resblocks.2.proj.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.0.resblocks.2.norm1.linear.weight` | parameter | `[256, 256]` | `[256, 256]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.0.resblocks.2.norm1.linear.bias` | parameter | `[256]` | `[256]` | identity |
| `inner_model.unet.u_blocks.0.resblocks.2.conv1.weight` | parameter | `[64, 128, 3, 3]` | `[3, 3, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.0.resblocks.2.conv1.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.0.resblocks.2.norm2.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.0.resblocks.2.norm2.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.u_blocks.0.resblocks.2.conv2.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.0.resblocks.2.conv2.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.1.resblocks.0.proj.weight` | parameter | `[64, 128, 1, 1]` | `[1, 1, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.1.resblocks.0.proj.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.1.resblocks.0.norm1.linear.weight` | parameter | `[256, 256]` | `[256, 256]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.1.resblocks.0.norm1.linear.bias` | parameter | `[256]` | `[256]` | identity |
| `inner_model.unet.u_blocks.1.resblocks.0.conv1.weight` | parameter | `[64, 128, 3, 3]` | `[3, 3, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.1.resblocks.0.conv1.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.1.resblocks.0.norm2.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.1.resblocks.0.norm2.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.u_blocks.1.resblocks.0.conv2.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.1.resblocks.0.conv2.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.1.resblocks.1.proj.weight` | parameter | `[64, 128, 1, 1]` | `[1, 1, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.1.resblocks.1.proj.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.1.resblocks.1.norm1.linear.weight` | parameter | `[256, 256]` | `[256, 256]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.1.resblocks.1.norm1.linear.bias` | parameter | `[256]` | `[256]` | identity |
| `inner_model.unet.u_blocks.1.resblocks.1.conv1.weight` | parameter | `[64, 128, 3, 3]` | `[3, 3, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.1.resblocks.1.conv1.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.1.resblocks.1.norm2.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.1.resblocks.1.norm2.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.u_blocks.1.resblocks.1.conv2.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.1.resblocks.1.conv2.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.1.resblocks.2.proj.weight` | parameter | `[64, 128, 1, 1]` | `[1, 1, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.1.resblocks.2.proj.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.1.resblocks.2.norm1.linear.weight` | parameter | `[256, 256]` | `[256, 256]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.1.resblocks.2.norm1.linear.bias` | parameter | `[256]` | `[256]` | identity |
| `inner_model.unet.u_blocks.1.resblocks.2.conv1.weight` | parameter | `[64, 128, 3, 3]` | `[3, 3, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.1.resblocks.2.conv1.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.1.resblocks.2.norm2.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.1.resblocks.2.norm2.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.u_blocks.1.resblocks.2.conv2.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.1.resblocks.2.conv2.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.2.resblocks.0.proj.weight` | parameter | `[64, 128, 1, 1]` | `[1, 1, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.2.resblocks.0.proj.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.2.resblocks.0.norm1.linear.weight` | parameter | `[256, 256]` | `[256, 256]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.2.resblocks.0.norm1.linear.bias` | parameter | `[256]` | `[256]` | identity |
| `inner_model.unet.u_blocks.2.resblocks.0.conv1.weight` | parameter | `[64, 128, 3, 3]` | `[3, 3, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.2.resblocks.0.conv1.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.2.resblocks.0.norm2.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.2.resblocks.0.norm2.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.u_blocks.2.resblocks.0.conv2.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.2.resblocks.0.conv2.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.2.resblocks.1.proj.weight` | parameter | `[64, 128, 1, 1]` | `[1, 1, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.2.resblocks.1.proj.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.2.resblocks.1.norm1.linear.weight` | parameter | `[256, 256]` | `[256, 256]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.2.resblocks.1.norm1.linear.bias` | parameter | `[256]` | `[256]` | identity |
| `inner_model.unet.u_blocks.2.resblocks.1.conv1.weight` | parameter | `[64, 128, 3, 3]` | `[3, 3, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.2.resblocks.1.conv1.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.2.resblocks.1.norm2.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.2.resblocks.1.norm2.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.u_blocks.2.resblocks.1.conv2.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.2.resblocks.1.conv2.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.2.resblocks.2.proj.weight` | parameter | `[64, 128, 1, 1]` | `[1, 1, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.2.resblocks.2.proj.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.2.resblocks.2.norm1.linear.weight` | parameter | `[256, 256]` | `[256, 256]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.2.resblocks.2.norm1.linear.bias` | parameter | `[256]` | `[256]` | identity |
| `inner_model.unet.u_blocks.2.resblocks.2.conv1.weight` | parameter | `[64, 128, 3, 3]` | `[3, 3, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.2.resblocks.2.conv1.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.2.resblocks.2.norm2.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.2.resblocks.2.norm2.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.u_blocks.2.resblocks.2.conv2.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.2.resblocks.2.conv2.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.3.resblocks.0.proj.weight` | parameter | `[64, 128, 1, 1]` | `[1, 1, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.3.resblocks.0.proj.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.3.resblocks.0.norm1.linear.weight` | parameter | `[256, 256]` | `[256, 256]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.3.resblocks.0.norm1.linear.bias` | parameter | `[256]` | `[256]` | identity |
| `inner_model.unet.u_blocks.3.resblocks.0.conv1.weight` | parameter | `[64, 128, 3, 3]` | `[3, 3, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.3.resblocks.0.conv1.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.3.resblocks.0.norm2.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.3.resblocks.0.norm2.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.u_blocks.3.resblocks.0.conv2.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.3.resblocks.0.conv2.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.3.resblocks.1.proj.weight` | parameter | `[64, 128, 1, 1]` | `[1, 1, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.3.resblocks.1.proj.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.3.resblocks.1.norm1.linear.weight` | parameter | `[256, 256]` | `[256, 256]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.3.resblocks.1.norm1.linear.bias` | parameter | `[256]` | `[256]` | identity |
| `inner_model.unet.u_blocks.3.resblocks.1.conv1.weight` | parameter | `[64, 128, 3, 3]` | `[3, 3, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.3.resblocks.1.conv1.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.3.resblocks.1.norm2.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.3.resblocks.1.norm2.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.u_blocks.3.resblocks.1.conv2.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.3.resblocks.1.conv2.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.3.resblocks.2.proj.weight` | parameter | `[64, 128, 1, 1]` | `[1, 1, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.3.resblocks.2.proj.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.3.resblocks.2.norm1.linear.weight` | parameter | `[256, 256]` | `[256, 256]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.3.resblocks.2.norm1.linear.bias` | parameter | `[256]` | `[256]` | identity |
| `inner_model.unet.u_blocks.3.resblocks.2.conv1.weight` | parameter | `[64, 128, 3, 3]` | `[3, 3, 128, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.3.resblocks.2.conv1.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.u_blocks.3.resblocks.2.norm2.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.u_blocks.3.resblocks.2.norm2.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.u_blocks.3.resblocks.2.conv2.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.u_blocks.3.resblocks.2.conv2.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.mid_blocks.resblocks.0.norm1.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.mid_blocks.resblocks.0.norm1.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.mid_blocks.resblocks.0.conv1.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.mid_blocks.resblocks.0.conv1.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.mid_blocks.resblocks.0.norm2.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.mid_blocks.resblocks.0.norm2.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.mid_blocks.resblocks.0.conv2.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.mid_blocks.resblocks.0.conv2.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.mid_blocks.resblocks.0.attn.norm.norm.weight` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.mid_blocks.resblocks.0.attn.norm.norm.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.mid_blocks.resblocks.0.attn.qkv_proj.weight` | parameter | `[192, 64, 1, 1]` | `[1, 1, 64, 192]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.mid_blocks.resblocks.0.attn.qkv_proj.bias` | parameter | `[192]` | `[192]` | identity |
| `inner_model.unet.mid_blocks.resblocks.0.attn.out_proj.weight` | parameter | `[64, 64, 1, 1]` | `[1, 1, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.mid_blocks.resblocks.0.attn.out_proj.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.mid_blocks.resblocks.1.norm1.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.mid_blocks.resblocks.1.norm1.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.mid_blocks.resblocks.1.conv1.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.mid_blocks.resblocks.1.conv1.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.mid_blocks.resblocks.1.norm2.linear.weight` | parameter | `[128, 256]` | `[256, 128]` | out,in -> in,out; transpose(1,0) |
| `inner_model.unet.mid_blocks.resblocks.1.norm2.linear.bias` | parameter | `[128]` | `[128]` | identity |
| `inner_model.unet.mid_blocks.resblocks.1.conv2.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.mid_blocks.resblocks.1.conv2.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.mid_blocks.resblocks.1.attn.norm.norm.weight` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.mid_blocks.resblocks.1.attn.norm.norm.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.mid_blocks.resblocks.1.attn.qkv_proj.weight` | parameter | `[192, 64, 1, 1]` | `[1, 1, 64, 192]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.mid_blocks.resblocks.1.attn.qkv_proj.bias` | parameter | `[192]` | `[192]` | identity |
| `inner_model.unet.mid_blocks.resblocks.1.attn.out_proj.weight` | parameter | `[64, 64, 1, 1]` | `[1, 1, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.mid_blocks.resblocks.1.attn.out_proj.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.downsamples.1.conv.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.downsamples.1.conv.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.downsamples.2.conv.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.downsamples.2.conv.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.downsamples.3.conv.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.downsamples.3.conv.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.upsamples.1.conv.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.upsamples.1.conv.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.upsamples.2.conv.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.upsamples.2.conv.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.unet.upsamples.3.conv.weight` | parameter | `[64, 64, 3, 3]` | `[3, 3, 64, 64]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.unet.upsamples.3.conv.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.norm_out.norm.weight` | parameter | `[64]` | `[64]` | identity |
| `inner_model.norm_out.norm.bias` | parameter | `[64]` | `[64]` | identity |
| `inner_model.conv_out.weight` | parameter | `[3, 64, 3, 3]` | `[3, 3, 64, 3]` | OIHW -> HWIO; transpose(2,3,1,0) |
| `inner_model.conv_out.bias` | parameter | `[3]` | `[3]` | identity |
