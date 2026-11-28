# Stage 7: full DIAMOND observation-rollout graph

`DiamondRolloutModel` now runs the loaded Needle denoiser through the existing
runtime's nested loops. No runtime, scheduler, state-store or mathematical kernel
changes were required. The implementation imports no external ML framework.

The graph is:

```text
rollout loop (one iteration per generated frame)
  init_frame: supplied noise, latest action, reset sigma schedule
  denoise loop: denoiser + Euler update, advance row's sigma schedule
  commit_frame: append frame to history, rotate action history, emit frame
```

History, actions, remaining noise and sigma schedules travel on explicit tensor
edges. The runtime owns loop advancement, request isolation and cleanup; the
adapter has no request-keyed dictionary or independent scheduler. No StateSpec
or cross-node StateHandle access is needed. History stays fixed throughout each
frame. Weights are loaded once and shared by the denoise component. Sigma and
next_sigma are per batch row, including mixed iteration/budget batches.

Host inputs are normalized history `(T,C,H,W)`, actions `(T,)`, next_actions
`(F,)` and noises `(F,C,H,W)`. The host boundary validates shapes, finite values,
action IDs and requested bounds. Requested `rollout` and `denoise` loop limits
must fit available inputs/deployment bounds. Defaults are supplied frame count
and three denoise steps. Deployment bounds default to 16 frames and 8 steps and
can be configured at adapter construction. There is no model-internal RNG.

Each commit can stream one detached device frame tensor. Final output includes
`final_frame`, `final_history` and `final_actions`; requested output subsets are
supported. These are observation rollouts, without reward/end prediction or a
policy. Device tensors are not automatically encoded as HTTP media responses.

## Correctness evidence

The pinned Breakout checkpoint was run on native CPU and NumPy CPU through:

1. The handwritten Needle sampler, separately for each request.
2. The full SerialExecutor graph.
3. The continuous Scheduler/Engine graph with a maximum batch of two.

Requests use saved fixture rows with `(frames, steps)` of `(3,3)` and `(2,2)`.
Both backends produce **bitwise identical final frames, histories, actions and
all five streamed frames** relative to standalone Needle. Each scheduler run
executes exactly **13 denoiser row evaluations** and forms actual batches of two.
Tensor/NDArray host reads are forbidden throughout serial/scheduler execution,
including ingestion and postprocessing. Outputs and streamed frames have no
retained autograd history.

Tracked reports: [native CPU](results/stage7/native.json),
[NumPy CPU](results/stage7/numpy.json). Reports contain source/array hashes, exact
checks, scheduler membership/iteration traces and work counts, without treating
execution times as benchmark data. Large arrays remain ignored in `.reference`.

New unit tests use a small checkpoint-loaded real Needle denoiser. They cover
one/two/three steps and frames, an explicitly formed batch with different loop
positions and budgets, exact frame streams, cancellation without contaminating
a survivor, output selection, deployment bounds and invalid limits. They also
run all 18 generic validation checks (engine/scheduler modes) through the new
`needle.harness.diamond.diamond_spec`, including row permutation, arrivals,
failure cleanup, memory waves and autograd checks. These small-model harness
checks are not a full pinned-checkpoint Stage 8 campaign.

Independent original-DIAMOND parity remains as documented in
[precision diagnosis](a3_precision.md): small quantization crossings still fail
the strict pixel gate. No reference substitutions or tolerance changes were
introduced into the runtime adapter. Exact runtime-to-standalone equality does
not mean exact equality with the original framework implementation.

Full runtime/harness/Diamond regression suites pass: **285 passed, 1 skipped**
on NumPy; **353 passed, 7 skipped** on NDArray. Ruff and array/source-hash
integrity checks pass for this change.

## Use the model spec

With an already loaded and evaluated Needle `Denoiser` named `module`:

```python
from needle.harness.diamond import diamond_spec
from needle.harness.validation import ValidationConfig, validate

spec = diamond_spec(module, max_frames=4, max_denoise_steps=3, default_frames=2)
report = validate(spec, ValidationConfig(
    n_requests=4, max_active=2,
    loop_limit_choices={"rollout": [1, 2], "denoise": [1, 2, 3]},
))
report.raise_if_failed()
```

The spec creates deterministic host requests, fresh adapters sharing loaded
weights and a runtime-free handwritten baseline. Requests with the same index
and limits reuse identical actions/noise. The comparison gate is exact; it does
not silently accept a batching-dependent quantization difference.

To reproduce the real-checkpoint smoke from the repo root (existing reference
setup/CPU backend required; output directory must be new):

```sh
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=nd PYTHONPATH=needle_implementation/python python needle_implementation/tools/diamond_runtime_parity.py --out .reference/diamond/stage7-native-fresh
```

Repeat with `NEEDLE_BACKEND=np` and a new directory for NumPy. All runs are CPU
correctness checks, not throughput benchmarks or CUDA validation.

## Remaining gates

This lands the full runtime path and a real-model harness spec. The follow-up
[Stage 8 CPU campaign](stage8_validation.md) now passes all 18 checks on the pinned
checkpoint on both backends. Keep the independent numerical reference discrepancy
explicit and broaden observation inputs/concurrency. Benchmark measurement fixes
remain next.

The adapter pads future noise/action queues to the deployment bound and rotates
them on device at frame boundaries. This is a bounded implementation baseline,
not an optimized streaming noise source; its copying and memory cost must be
included in later profiles. Generic runtime review findings remain open even
though this adapter avoids StateStore tensor conversion. Fix benchmark
accounting/timing before claiming speedups; see [benchmark readiness](benchmark_readiness.md).
