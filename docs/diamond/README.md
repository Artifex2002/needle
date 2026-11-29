# DIAMOND: pinned reference and next steps

## Implementation boundary

Needle's model, operators, layers, autograd, runtime, scheduler, and serving code
must use our own Needle implementation and code written from scratch. External
framework abstractions (including PyTorch, TensorFlow, and JAX) are not permitted
in the implementation. See the repository root `AGENTS.md`.

The original PyTorch DIAMOND may run in a separate reference environment for
numerical validation and benchmarking. Reference-only tooling may decode its
checkpoint and export named plain arrays (`.npz` plus JSON metadata). The Needle
loader must consume those arrays without importing a framework or wrapping the
reference model. No reference dependencies were installed for step 1; step 2 uses a separate ignored CPU reference environment.

## Step 1 completed: choose and pin the reference

Machine-readable contract: [`reference.lock.json`](reference.lock.json).

- Original source: `eloialonso/diamond`, commit
  `5bcd1599755b4f2fae8e5e079e02f0728e174965` (Atari main branch).
- Checkpoint: `eloialonso/diamond` on Hugging Face, revision
  `5d4abca9af6ab1b3ab1c6fc228cacb7281130f7f`,
  `atari_100k/models/Breakout.pt` (54,309,405 bytes).
- Checkpoint SHA-256:
  `08404d2c49d23c49c211243b11af1a0d57d467bf3b25b94bcca9eb3aef1c63db`.
- Architecture and environment configs come from that same checkpoint repository
  revision. `upstream_config/agent.yaml` and `env.yaml` are exact snapshots;
  `upstream_config/trainer.yaml` is from the pinned Git source. These are upstream
  reference files, not Needle runtime configs. Upstream uses Hydra interpolation.
- Set both environment IDs to `BreakoutNoFrameskip-v4`, following upstream
  `src/play.py:prepare_play_mode`; the downloaded environment config leaves the
  train ID null. Expect four minimal actions; verify the checkpoint embedding
  shape in step 2 before treating this as an observed checkpoint property.
- Initial correctness target: CPU, float32 weights/activations, int64 reference
  action indices, eval mode, gradients disabled, no autocast or TF32.
- Initial scope: the observation denoiser and its frame sampler. Reward/end
  prediction and the learned policy are not required for supplied-action rollout
  parity. They are additional components if we later benchmark the full agent.

### Preprocessing and numerical conventions

The source evidence is in `src/envs/env.py`, `src/envs/atari_preprocessing.py`,
`src/models/blocks.py`, `src/models/diffusion/denoiser.py`, and
`src/models/diffusion/diffusion_sampler.py` at the pinned commit.

1. RGB Atari observations: frame skip 4, max-pool the last two frames, resize to
   64 x 64 with the reference's `cv2.INTER_AREA`, then float32 normalization
   `pixel / 255 * 2 - 1`. Preserve preprocessing parity or supply already
   preprocessed fixtures. Any Needle-side resizing must be implemented from scratch.
2. History is four frames, oldest first: reference shape `(B,4,3,64,64)`,
   flattened to `(B,12,64,64)` for a denoiser call. Noisy next frame is
   `(B,3,64,64)`; action history is `(B,4)`. Record Needle layout conversions.
3. Three first-order Euler steps; sigma minimum 0.002, maximum 5, rho 7;
   churn 0, noise multiplier 1. Append terminal sigma 0 to the Karras schedule.
   Upstream initializes the frame with **unit normal noise without multiplying
   by sigma_max**. Preserve that behavior rather than substituting another EDM sampler.
4. The denoiser first adjusts sigma to `sqrt(sigma^2 + 0.3^2)` before computing
   its EDM coefficients (`sigma_data=0.5`). Observation conditioning is divided
   by sigma_data. Preserve the reference operation order.
5. Quantize each denoised prediction: clamp to [-1,1], map to [0,255], truncate
   to uint8, then normalize back to [-1,1]. This occurs inside each denoiser call.
6. GroupNorm: groups `max(1, channels // 32)`, epsilon 1e-5. The middle U-Net
   blocks always have attention, even though `attn_depths=[0,0,0,0]`.
7. Fourier feature weights are saved buffers and must come from the checkpoint.
   Do not regenerate them. Save actual noise arrays; matching RNG seeds across
   different backends is insufficient to establish input equality.

### Dependencies: reference environment only

[`requirements.reference.txt`](requirements.reference.txt) preserves the upstream
requirements, including torch 2.4.1, NumPy 1.26.0, Hydra 1.3, and OpenCV 4.10.0.84.
Upstream recommends Python 3.10. This is an upstream direct-dependency snapshot,
not a resolved transitive lock or a tested environment on this machine. Step 2
must record actual installed versions and hardware. Keep this environment separate
from Needle. Do not install Atari ROMs or the complete interactive game stack
just to run a synthetic denoiser parity check.

### Retrieve and verify artifacts (no ML libraries required)

From the repository root:

```bash
python needle_implementation/tools/diamond_reference.py fetch
python needle_implementation/tools/diamond_reference.py verify
```

Downloads use immutable URLs and verify file lengths and SHA-256 hashes. Cache:
`.reference/diamond/` (ignored by Git). Existing corrupt files cause an error;
remove only the named corrupt cache file and rerun fetch. The helper never loads
or executes the `.pt` checkpoint. Large checkpoints stay out of Git.

To recreate a separate upstream source checkout:

```bash
git clone https://github.com/eloialonso/diamond.git .reference/diamond/upstream
git -C .reference/diamond/upstream checkout --detach 5bcd1599755b4f2fae8e5e079e02f0728e174965
```

Artifact checksums have been verified. Step 2 subsequently decoded the checkpoint
and executed the original denoiser on CPU; see the results below. No Needle
numerical parity or GPU performance claim follows from these reference runs.

## Step 2 completed: CPU reference inventory and fixtures (A0)

The following workflow has been implemented and run. See the
[reference tooling guide](../../needle_implementation/tools/reference/README.md)
for exact regeneration commands, [executed inventory](fixtures/inventory.md),
[weight mapping](fixtures/weight_mapping.json), and
[validation results](validation.step2.json).

- Original checkpoint loaded strictly: 235 parameter tensors, one Fourier buffer,
  action embedding `(4,64)` confirming four actions.
- Saved batch-1 and batch-2 direct-call fixtures and three-frame supplied-action
  rollouts, including raw model outputs, EDM coefficients, quantized predictions,
  Euler trajectories, and per-block outputs.
- Native sampler and explicit saved-noise replay agree exactly. Two fresh CPU
  exporter processes produced identical logical hashes for all 709 exported arrays.
- Compact inputs/expected outputs/metadata live in `docs/diamond/fixtures/`;
  large weight/block arrays remain under ignored `.reference/diamond/fixtures/`.
- Synthetic observations establish a numerical oracle, not visual quality, emulator
  preprocessing parity, Needle correctness, or serving performance.

One reference direct-call pixel crosses a quantization boundary between batches:
raw output max difference is about 5.6e-6, quantized difference is 2/255. The first
row's three rollout frames match exactly. Compare raw outputs and quantized bins
separately when implementing Needle; do not demand bitwise batch invariance.

Implemented workflow:

1. Create a separate reference-only environment using Python 3.10 and the pinned
   direct dependencies. Install only what the fixture runner imports; record
   resolved versions. Keep reference tooling outside `python/needle/`, for example
   under `needle_implementation/tools/reference/`.
2. Write a fixture exporter against the exact source revision. Decode the
   checkpoint in that reference-only process, select denoiser weights, verify
   action count and shapes, and export every parameter and buffer as named plain
   arrays. Produce a key/shape/dtype table and explicit layout-mapping rules.
3. Use saved inputs for batch sizes 1 and 2: uint8-grid normalized frame histories,
   valid action histories, float32 noisy frames, sigma values, and fresh frame
   noise for a short supplied-action rollout. Begin with synthetic inputs to
   avoid an emulator dependency; later add real observations for realism/quality.
4. Run one denoiser call and a three-step frame through the original model.
   Hook modules and inventory functional operations too (module hooks alone miss
   `F.group_norm`, interpolation, concatenation, etc.). Save per-block results,
   raw model output, EDM coefficients, quantized predictions, and Euler states.
5. Save a short rollout with histories fixed within each frame and advanced only
   at the frame boundary. Record actions, initial history, every noise array,
   array hashes, source/checkpoint/config pins, and actual environment versions.
6. Write `inventory.md` and fixture metadata with documented comparison tolerances.
   Run the reference exporter twice on the same supplied arrays to check
   reproducibility. Do not claim Needle parity until Needle implements the path.

A0 exit achieved: reference inventory, framework-independent weight export, and
reproducible fixtures for one call, one frame, and a short rollout. Next is A1/A2
(see [operator audit](operator_audit.md)):
implement missing operators and blocks in Needle, checking against these arrays.
As soon as the first Needle denoiser call matches, wrap it as a Component and
exercise a minimal graph, preserving the early integration checkpoint in plan.md.

## A1 implementation progress

Completed CPU-validated primitive batches:
GroupNorm/AdaGroupNorm, SiLU, sin/cos, concat/splits, nearest upsampling,
clamp/floor, and detached float32 uint8-grid quantization. See
[normalization validation](a1_normalization.md) and
[trig/concat validation](a1_trig_concat.md), [image operations](a1_image.md),
and [overall progress](progress.md). The [existing-operator audit](a1_existing_ops.md)
passes the covered CPU numerical gate. A2 assembly and the DIAMOND-specific
action lookup are now implemented; see below. Native batched-kernel work and
CUDA validation remain open.

## A2 observation denoiser implemented

The full from-scratch Needle observation denoiser, strict plain-array loader, and
one-node runtime checkpoint are implemented. Raw CPU calls at batches 1/2 pass
the original reference tolerance. The graph matches standalone execution exactly;
one batch-1 quantized pixel differs from the reference by one bin. See
[A2 results and precision methodology](a2_model.md). A3 frame sampling and a short
supplied-action/noise rollout are implemented with strict reference parity still
open; see [A3 sampling evidence and next work](a3_sampling.md). CUDA remains unvalidated.

The first quantization mismatch is now isolated with identical-input precision
oracles and a diagnostic intervention; see [precision evidence](a3_precision.md).
For remaining runtime work and fair speed comparisons, see
[benchmark readiness](benchmark_readiness.md).

The full runtime rollout graph and real-model harness spec are now implemented.
See [Stage 7 correctness evidence and usage](stage7_runtime.md).

The pinned-checkpoint Stage 8 CPU campaign now passes all 18 checks on both
backends; see [validation results and limitations](stage8_validation.md).

CPU benchmark accounting and timing now use the [schema 2 measurement contract](benchmark_measurement.md).

The [initial CPU benchmark pilot](cpu_benchmark_pilot.md) is complete: all work/result
gates pass, with no consistent throughput gain on this CPU.

[Profile-guided CPU compaction and controlled A/B](cpu_compaction.md) now show a
backend throughput gain; the first mixed-budget scheduling ablations remain near parity.

See [the rejected matmul trial, arrival tests and graphs](tiled_matmul_and_arrivals.md)
and [the ordered remaining-work checklist](remaining_work.md).
