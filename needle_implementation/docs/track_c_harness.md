# Track C: validation and benchmark harness (Varun)

Code: `python/needle/harness/`. Tests: `tests/harness/`. Both harnesses take a
`ModelSpec` (`harness/spec.py`) and know nothing else about the model, so
rerunning on DIAMOND means writing one spec. `toy_rollout` (`harness/toy.py`) is a
DIAMOND-shaped stand-in: nested `rollout`/`denoise` loops, a batchable stateless
denoiser, a stateful commit node with a bounded frame history, streamed frames.

```bash
cd needle_implementation
export NEEDLE_BACKEND=np PYTHONPATH=python
python -m needle.harness validate                       # all checks, both modes
python -m needle.harness validate --model decoder       # toy | fusion | decoder | nested
python -m needle.harness bench --n 16 --ablations --out bench_results/toy
python -m pytest tests/harness -q
python tools/cuda_check.py --reference-python /path/to/reference/bin/python --out /tmp/new-cuda-check  # correctness only
```

## Validation (Stage 8 gate)

Every check compares against *isolated* runs (one request alone in a fresh engine)
and runs in `engine` (Stage 3, serial) and `scheduler` (Stage 4, batching) mode.

| Check | Asserts |
|---|---|
| `matches_reference` | runtime == the spec's handwritten, runtime-free implementation |
| `batched_equals_isolated` | all requests together == each alone |
| `order_invariance` | reversed and shuffled submission order (so batch-row order) give the same results |
| `staggered_arrivals` | requests arriving between rounds, with refill, give the same results |
| `mixed_limits_independent` | different loop limits finish in different rounds |
| `cancellation_cleanup` | pending and active cancels; survivors unchanged; engine empty after |
| `failure_cleanup` | a transient failure (after state was staged) leaves no corruption; a permanent one cleans up |
| `streamed_outputs_match` | streamed partials (frames/tokens) equal the isolated run's: none dropped, duplicated or reordered |
| `no_autograd_history` | no committed output or state tensor has an autograd graph; none alive afterwards |
| `bounded_memory` | queues within limits, state within the declared bound, no tensors outlive the run (baseline taken after weights load) |

A check that exercises nothing is reported as **SKIP**, not PASS (no loop limits to
vary, no streamed outputs, no reference, or no request arriving while others were
active, which a one-step model cannot do under batching). Skips do not fail the gate,
so read the skip list before treating a run as full coverage.

The three Stage 5 demos are wrapped as specs (`harness/stage5.py`: `fusion`,
`decoder`, `nested`, each with a NumPy reference), so "Stage 5 demos still pass" is
part of the same gate; none fails a check (`fusion` skips the loop-limit and
streaming checks).

Negative tests plant bugs (batch-coupled component, state kept on the component,
`requires_grad` weights, hoarded tensors, dropped stream frames, wrong reference) and assert the matching
check fails, so a green run means something.

Using it from code:
```python
from needle.harness import validate, ValidationConfig
report = validate(spec, ValidationConfig(n_requests=12, require_batching=True))
report.raise_if_failed()          # acceptance gate; report.to_dict() for CI
```

## Benchmarks (Stage 9 tooling)

Executors replay the *same* requests (same inputs, ids, loop limits):
`handwritten` (spec reference, FIFO), `serial_graph` (`Engine.step`, one request at
a time), `fixed_cohort` (batches of `max_active`, next cohort waits), `continuous`
(Stage 4 scheduler). Workloads: `equal`, `staggered`, `mixed_horizons`,
`mixed_budgets`, `bursts` (`harness/workloads.py`), open-loop arrival times.

Stage 9 ablations (`--ablations`), each removing one feature from `continuous`:
`fixed_cohort` (no continuous refill), `continuous_no_batching` (one request per
forward), `continuous_same_step` (only requests at the same loop iteration batch, i.e.
no mixed-step batching). All still must produce identical results.

Counting is declared per spec, not inferred. `ModelSpec.work_counts(request)` gives the
expected outputs (frames/tokens) and evaluation rows; `evaluation_nodes` says which
graph nodes count as evaluations (the denoiser only, for the toy and DIAMOND specs);
`reference_with_stream` lets the handwritten baseline emit outputs and report rows as it
computes. Every executor's actual counts are compared with the expected ones
(`work_counts_match`), and a run that does a different amount of work raises.

Metrics: latency p50/p95 (arrival to finish, includes admission wait), admission
wait, time to first output (first streamed partial; completion if the executor has
no partials), requests/s, outputs/s, evals/s (evaluation-node rows), mean batch
size, occupancy (mean rows per forward / capacity), queue wait (scheduler traces),
scheduling overhead (busy time not inside component forwards), optional peak memory
(`peak_python_memory_mb`: Python allocations only, not native or device tensors).
Warmup requests are run and discarded; timing is CPU-only (CUDA timing is rejected);
`--real-idle` sleeps through arrival gaps instead of skipping them. A run raises
`BenchmarkMismatch` if any executor's results differ from `serial_graph`.
`--out DIR` saves `results.json` (config, environment, git commit, per-request
records, scheduler traces), `summary.csv` and the command.

## Findings so far (for the stage owners)

1. **Fixed: `Engine.cancel()` crashed on a pending request** whose queue neighbours
   carry ndarray payloads (`deque.remove` compares `Request`s with `==`, which compares
   the arrays). One-line fix in `runtime/engine.py`, regression test in
   `tests/harness/test_validation.py`. Landed on `main` in `a7e2bf4` without a
   separate review of the Stage 3 change.
2. **`SerialExecutor` cannot run stateful components** (no state store, so
   `forward_with_state` is never reachable). The serial baseline therefore uses
   `Engine.step()` with one active request. DIAMOND's frame history is stateful.
3. **One failing request fails its whole batch** (with `max_attempts=1` every request
   in the failing forward fails). Reported by `failure_cleanup` as "collateral"; pass
   `strict_failure_isolation=True` to make it a failure. Each failed forward uses up an
   attempt for every request in it, so raising `max_attempts` does not help batch-mates
   that keep being batched with the bad request. **Open:** accept this or isolate
   failures (e.g. bisect-and-retry). To reproduce, from `needle_implementation/`
   (engine mode passes, scheduler mode fails):
   `PYTHONPATH=python NEEDLE_BACKEND=np python -m needle.harness validate --only failure_cleanup --strict-failure-isolation`

## Verified / not verified

- `tests/runtime` + `tests/harness` pass on both `NEEDLE_BACKEND=np` and `nd`
  (compiled CPU backend; build with `make`, which needs `pybind11`; PyYAML is
  needed by the Stage 5 tests; the repo venv now has both). CMake takes the first Python it
  finds, so on a Mac with Homebrew Python run it as
  `VIRTUAL_ENV=<venv> PATH=<venv>/bin:$PATH make`, and delete `build/CMakeCache.txt` after a
  failed configure.
- **Reported by Ashutosh, not re-run by me:** the pinned-checkpoint Stage 8 CPU campaign passes 18/18 checks on both
  backends (`docs/diamond/stage8_validation.md`), and a user-run Tesla T4 passed correctness review
  (`docs/diamond/cuda_t4_review.md`; the runner's aggregate status was *failed* and is kept in that file).
- What I ran on the merged code: the same 18 checks on the DIAMOND rollout spec with a **small shape and random
  weights** on compiled CPU, with exact matching. That shows batching leaves results unchanged for the
  model structure; it says nothing about the real checkpoint or about speed.
- **GPU benchmark timing is disabled** (`bench.sync_device` raises for non-CPU devices) until Needle has a tested
  synchronization API. The old behaviour copied an output to the host after every component. Benchmarks are CPU-only;
  native and device memory are not measured (`peak_native_memory_mb` / `peak_device_memory_mb` are empty).
- Still open: the decision on batch-failure isolation, and any speedup claim: see
  `docs/diamond/benchmark_readiness.md` and `docs/diamond/cpu_benchmark_pilot.md` for what Ashutosh measured.
- The toy model is tiny, so Python scheduling overhead dominates (about two thirds of
  busy time). Treat toy numbers as a tooling check, not as batching results.

## CPU benchmark measurement update

The harness now uses schema 2: explicit output/evaluation units, streamed
handwritten timing, every-repeat result/work checks, alternating executor order,
and `peak_python_memory_mb` (native/device byte metrics unavailable). CUDA timing
is rejected until a native synchronization API is validated. See
[the DIAMOND measurement contract](../../docs/diamond/benchmark_measurement.md).
