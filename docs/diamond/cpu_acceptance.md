# Expanded CPU numerical acceptance

The pinned Breakout observation model passes the explicit
[numerical policy](numerical_acceptance.md) on both native CPU and NumPy.
This closes the scoped numerical implementation gate, while **strict float32
free-rollout equality remains failing**. No reference outputs are substituted
into Needle inference, and no framework dependency enters the implementation.

## Inputs and results

The expanded fixture has two real gameplay windows and two synthetic seeds,
each generating eight frames with three denoiser calls/frame: **96 calls/backend**.
The real windows come from the same recorded episode, rows 65536 and 67536 of
[the Breakout gameplay dataset](https://huggingface.co/datasets/tsilva/gymrec__BreakoutNoFrameskip_dash_v4/blob/main/README.md),
pinned at `3796b13864b097f00a3aef72b7441927af11cdb4`.
The [input manifest](fixtures/acceptance/manifest.json) pins the shard SHA256,
rows, noise seeds/array hashes and preparation versions. Four held raw actions
are grouped, the final two RGB observations max-pooled, resized with OpenCV
INTER_AREA to 64x64 and converted to CHW uint8, matching the pinned preprocessing
path. No ROM/emulator run is required. Recorded future observations are retained
as data, but no prediction-quality/reward claim is made from them.

| Check | Native CPU | NumPy |
| --- | --- | --- |
| Identical-input raw outputs, original rtol=1e-4/atol=1e-5 against reference float32 | 96/96 pass | 96/96 pass |
| Raw/pre-quantization float64 precision-aware gates | 192/192 pass | 192/192 pass |
| Quantization interval and maximum-one-code local difference | 96/96 pass | 96/96 pass |
| Strict quantized calls differing | 13/96 | 13/96 |
| Total differing local quantized values | 13 | 14 |
| Exact supplied noise/schedule/history/action protocol | 4/4 cases | 4/4 cases |
| Real eight-frame serial/scheduled outputs vs isolated Needle | exact | exact |
| Real scheduler accounting | 16 frames, 48 row evaluations, batch 2 | same |
| Host readback guard inside own rollout and full runtime | pass | pass |

Each backend's reference replay consumes that backend's own recorded states,
using the pinned original implementation independently in float32 and float64.
Inputs and float32 weights are promoted unchanged for float64. The accepted
error budget is declared in the policy, with unchanged strict diagnostics also
reported. Five negative policy tests reject wrong bins away from boundaries,
multiple-code errors, off-grid/nonfinite values and a full-bin uncertainty
budget. Runtime comparisons cover the two real windows; existing synthetic
mixed-budget/batching and primitive/block fixture gates also remain required.

[Native numerical report](results/cpu_acceptance/native.acceptance.json),
[NumPy numerical report](results/cpu_acceptance/numpy.acceptance.json),
[native runtime report](results/cpu_acceptance/native.runtime.json),
[NumPy runtime report](results/cpu_acceptance/numpy.runtime.json), and
[provenance receipt](results/cpu_acceptance/campaign.json) contain the checks,
source hashes, pinned source/checkpoint identity and trace/oracle manifest hashes.
Trace and oracle manifests are tracked alongside reports; large arrays remain
in ignored `.reference/diamond/` and can be regenerated with the commands below.

## Strict longer-rollout diagnostic

![Strict free-rollout differences](figures/cpu_acceptance.png)

This comparison runs the original float32 model freely from identical initial
histories/actions/noise; it does not replay Needle's propagated histories.
Each backend has 4/32 frames bitwise equal. Differences reach 42/12288 channel
values in one frame, with maximum absolute difference 0.04705888 (six normalized
uint8 code intervals). Thus **the local one-code bound does not bound propagated
free-rollout differences to one code**. The observed local rounding crossings
and later divergence are preserved; this campaign does not prove long-horizon
perceptual quality, full-agent performance or arbitrary input/checkpoint fidelity.

Recreate PNG/SVG and the source-hash-linked data with:

```bash
MPLCONFIGDIR=/tmp/needle-acceptance-matplotlib python needle_implementation/tools/plot_acceptance.py
```

## Reproduce

Run from the repository root. Checkpoint preparation and the pinned separate
reference environment follow the existing reference lock/A0 instructions.
`prepare_acceptance_inputs.py` needs NumPy, Pillow, OpenCV and PyArrow in a data
preparation environment; those packages are not additions to Needle inference.
The committed input archive already avoids that preparation dependency for checks.
To regenerate it, place the pinned dataset shard at
`.reference/diamond/real-breakout/recording.parquet`, verify its manifest hash,
and run `python needle_implementation/tools/reference/prepare_acceptance_inputs.py
--out /tmp/new-acceptance-fixture` (the tool refuses to overwrite existing output).

For each backend, choose a **new** run directory and substitute `nd`/`np`:

```bash
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=nd PYTHONPATH=needle_implementation/python \
  python needle_implementation/tools/diamond_acceptance.py collect --out .reference/diamond/new-trace
PYTHONDONTWRITEBYTECODE=1 .reference/diamond/venv/bin/python \
  needle_implementation/tools/reference/export_acceptance.py \
  --trace .reference/diamond/new-trace --out .reference/diamond/new-oracle
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=nd PYTHONPATH=needle_implementation/python \
  python needle_implementation/tools/diamond_acceptance.py check \
  --trace .reference/diamond/new-trace --oracle .reference/diamond/new-oracle --out .reference/diamond/new-check
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=nd PYTHONPATH=needle_implementation/python \
  python needle_implementation/tools/diamond_runtime_parity.py \
  --acceptance-trace .reference/diamond/new-trace --out .reference/diamond/new-runtime
```

All experiments here used this Mac's CPU; no CUDA or performance measurement was
run. Next comes user-run Colab CUDA correctness, then valid GPU timing/native
memory accounting, then the representative performance matrix. Full reward/end
prediction and policy remain outside this observation-only gate.

Final combined regression commands (no GPU, weights not required by these suites):

```bash
PYTHONDONTWRITEBYTECODE=1 NEEDLE_BACKEND=np PYTHONPATH=needle_implementation/python \
  python -m pytest needle_implementation/tests/runtime needle_implementation/tests/diamond \
  needle_implementation/tests/harness needle_implementation/tests/backend -q -p no:cacheprovider
# Repeat with NEEDLE_BACKEND=nd; avoid competing CPU campaigns for elapsed-time tests.
```
