# Stage 3: engine, state ownership, request lifecycle

`needle.runtime.Engine` runs many requests of one model at once. It owns each request's cursor and state, commits a step only when it succeeds, and keeps every queue bounded.

```sh
cd needle_implementation
python -m pytest -q tests/runtime            # numpy backend, no build needed
make && NEEDLE_BACKEND=nd python -m pytest -q tests/runtime
```

## Using it

```python
from needle.runtime import Engine, EngineLimits

engine = Engine(model, limits=EngineLimits(max_active=8, max_pending=64, max_retained=64))
rid = engine.submit(request)      # raises EngineFull when the pending queue is full
engine.run_until_idle()           # minimal round-robin scheduler (one task per step)
value = engine.result(rid)        # postprocessed output; raises RequestFailed / RequestCancelled
```

`engine.status(rid)` returns `PENDING`, `ACTIVE`, `COMPLETED`, `FAILED` or `CANCELLED`. `engine.cancel(rid)` removes a pending request immediately, or stops an active one at the next step boundary. `on_event=callback` receives `Event(kind, request_id, detail)` for `submitted`, `admitted`, `delayed`, `declined`, `step`, `completed`, `failed` and `cancelled`.

## Lifecycle

```
submit -> PENDING --admit--> ACTIVE --steps--> COMPLETED | FAILED | CANCELLED --result()--> gone
```

Each step goes through **declare → admit → prepare → forward → commit**:

| Phase | What happens |
|---|---|
| declare | `Model.declare_state()` is checked once when the engine is built: unique names, owners are model nodes, shared state supplied. |
| admit | FIFO from the pending queue while `max_active` and `max_retained` allow. Creates the cursor (`SerialExecutor.start`) and `RequestState`, applying `Model.initial_state(request)`. An `admission(request) -> bool` policy may refuse the head request; it stays queued and is retried. |
| prepare | `Component.prepare_inputs`. Returning `None` declines: the task stays ready and is retried later. |
| forward | `Component.execute(group, states=handles)`, one `StateHandle` per request. State writes are **staged**, not applied. |
| commit | `cursor.complete(...)` then `RequestState.commit(...)`. Only now do the graph position and state advance. |

If the forward raises, nothing is committed for any request in the group. Each request is retried up to `max_attempts` times, then failed. Bad component outputs or invalid state writes fail only the request that caused them.

## State

| Category | Where it lives | Lifetime |
|---|---|---|
| Shared weights | `ComponentStore` | Engine |
| Persistent request state | `StateSpec(lifetime="request")` | Admission → end of request |
| Scratch | `StateSpec(lifetime="step")` | Reset to zeros after every commit |
| Shared read-only values | `StateSpec(lifetime="shared")` + `Engine(shared_state={...})` | Engine |
| Edge intermediates | `ExecutionCursor` | Until their last consumer (Stage 2) |

A spec with `capacity=N` is a **bounded history**: use `handle.append(name, t)`, which keeps the last N entries, and `handle.history_tensor(name)` to stack them. Without a capacity, use `handle.write(name, t)`. `shape` may use `-1` as a wildcard (an initial value is then required).

Access rules, enforced by `StateHandle`:
- Only the owner node can read or write a state.
- `intent="read"` and `lifetime="shared"` states are read-only; `intent="write"` is write-only.
- Writes are checked against the declared shape and stored detached, so no autograd history is kept across steps.

A stateful component overrides `forward_with_state`:

```python
class Denoise(Component):
    def forward_with_state(self, tensors, metas, states):
        for i, h in enumerate(states):           # one handle per request row
            frames = h.history_tensor("frames")  # read committed state
            ...
            h.append("frames", new_frame_i)      # staged until commit
        return {"y": out}
```

Stateless components keep implementing `forward` only; the default `forward_with_state` calls it.

## Bounds

| Bound | Effect when reached |
|---|---|
| `max_pending` | `submit` raises `EngineFull` (backpressure) |
| `max_active` | New requests wait in pending |
| `max_retained` | Admission pauses until callers collect results with `result()` |
| Bounded histories | Oldest entries are dropped |

When a request finishes, its state tensors, cursor (with its edge intermediates) and per-request component data (`Component.cleanup_request`) are released. `engine.stats()` reports `pending`, `active`, `retained` and `state_tensors`.

## Scheduler boundary (for Stage 4)

`step()` is a placeholder scheduler: it runs one task at a time, round-robin across requests. The real batching scheduler is `needle.runtime.Scheduler` (see `stage4_scheduler.md`). It uses these calls (plus `prepare` / `execute_prepared`, which split `execute` so tasks can be grouped by `batch_key` before running):

- `engine.ready_tasks() -> [Task]`: every ready invocation across active requests, in admission order. `Task.node` names the component; `Task.request_id` the request.
- `engine.execute(tasks) -> [request_id]`: runs tasks **for one node** as a single batched forward and returns the requests that committed. Group compatibility is the component's `batch_key` / `can_batch` (Stage 1).

The scheduler also calls `engine.admit()` between steps to let arrivals in. It never touches cursors or state directly.

## Changes to Stage 1 code

- `Component.execute(group, states=None)` and a new `Component.forward_with_state` (default calls `forward`). Existing callers are unaffected.
- `Model.initial_state(request)` hook (default `{}`).
- `backend_ndarray`: the compiled CPU backend is now optional, so `NEEDLE_BACKEND=np` imports without running `make`. The hw4 push had made it a hard requirement.

## Tests

`tests/runtime/test_stage3.py` covers interleaved vs. isolated equivalence, batched groups, initial state, rollback on failure (including writes staged before the failure), retry limits, declined preparation, state access rules, declaration checks, cancellation, delayed admission, bounds, and a 500-step run whose state stays bounded and detached. Deliberately breaking isolation, rollback, scratch reset or history bounds makes these tests fail.

## Next steps

Everyone: `git pull` first. Stage 3 changed `Component.execute` and `Model` (backward compatible) and made the compiled backend optional, so `tests/runtime` runs without `make`.

### Akshita: Stages 4–5

1. **Stage 4 scheduler** in `runtime/scheduler.py`, replacing `Engine.step()`. Each round: `admit()` new arrivals, group `ready_tasks()` by `Task.node` and the component's `batch_key`, pick a group fairly across queues, cap at `max_batch_rows`, call `execute(group)`. The engine stays policy-free.
2. **Native concat/split** to replace the NumPy `concat_rows` / `split_rows` in `runtime/device.py` before any timing.
3. **Tracing** (queue wait, chosen group, batch membership, execution time) in the format Varun's benchmark harness reads; agree it with him first.
4. **Stage 3 follow-up:** free cursor intermediates after their last consumer within a Walk (today they live until the Walk ends).
5. **Stage 4 exit test:** requests on different paths and loop iterations batch when compatible and finish independently; results equal the serial `step()` results.
6. **Stage 5:** serving layer (`submit` / `poll` / `result` / `cancel` over the engine, output events from `on_event`), registry, config YAML, the three demos.

### Varun: Stages 8–9 (tooling starts now)

Build against the existing engine and toy models now; rerun on DIAMOND when it lands.

1. **Validation harness:** reusable checks for any `Model`: batched = isolated, row reordering preserves results, mixed loop limits and arrivals, cancellation/failure cleanup, no retained autograd history, bounded memory. Run it on Stage 3 today; it becomes the acceptance gate for Stage 4 and Stage 7.
2. **Benchmark harness:** workload generator (equal, staggered, mixed horizons/budgets, bursts), metrics (p50/p95 latency incl. admission wait, time to first output, throughput, evals/s, batch occupancy, queue wait, scheduling overhead, peak memory), warmup and device-sync handling, saved configs/results/traces.
3. **Baselines:** handwritten serial Needle, `SerialExecutor`, fixed-cohort batched Needle. Continuous batching is added when Stage 4 lands.
4. **CUDA check on a Colab GPU:** build the CUDA backend and run `tests/hw4` and `tests/runtime` with `NEEDLE_BACKEND=nd`. Nobody has validated CUDA yet.

### Ashutosh: Stages 6–7, DIAMOND (Track A in `docs/plan.md`)

1. **A0 inventory and fixtures.** Pin one DIAMOND commit and Atari checkpoint, hook every module during one denoiser call and one 3-step frame, and save the inventory and fixtures.
2. **Missing operators.** Build them with PyTorch parity tests (GroupNorm, adaptive GroupNorm, SiLU, sin/cos, concat, nearest upsampling, softmax/attention, clamp/floor, faster batched matmul). The hw4 conv, flip, pad and dilate ops are on `main`.
3. **Map DIAMOND's runtime state onto Stage 3 now**, so Stage 7 doesn't need engine changes:

   | DIAMOND value | Stage 3 mechanism |
   |---|---|
   | Past frames (last L) | `StateSpec(..., capacity=L)` owned by the denoiser node; read with `history_tensor`, `append` at the frame boundary |
   | Past actions (last L) | Same, as a bounded history |
   | Noisy frame between denoising steps | A loop `carry` edge in the graph, not state |
   | Sigma schedule | Per-request metadata or a `lifetime="shared"` state |
   | Per-step noise | Scratch (`lifetime="step"`) or drawn inside the component |

   Updating histories only at the frame boundary matches the "commit after success" rule: the denoise loop reads them, the `CommitHistory` node appends.
4. **First sync point.** Once one denoiser call matches the fixture, wrap it as a `Component` (stateful parts in `forward_with_state`, one `StateHandle` per batch row) and run it through `Engine` with a one-node graph. Report anything the component or state interface can't express.

## Not in this stage
- Batching policy, fairness across queues, refill and tracing (Stage 4, Akshita).
- Serving API, registry, config (Stage 5, Akshita).
- Growing caches and recurrent state beyond bounded histories: the `StateSpec` / `StateHandle` interface leaves room for them.

## Hardened ownership and result bounds

`max_retained` reserves a result slot at admission, including initialization
failure, until `result()` collects success/failure/cancellation. Thus active plus
terminal reservations never exceed that cap; setting it below `max_active`
limits admission. No result is dropped. A pending cancellation stays PENDING in
the bounded pending queue if all result slots are occupied; it becomes CANCELLED
at the next admission boundary with space and never executes. Consumers must
collect terminal results to release backpressure.

State ingress, staged writes, and reads own independent device snapshots.
Mutating a returned tensor/list or the supplied initializer cannot commit state.
Only `write`/`append` followed by successful commit changes it. Handles expire at
commit. Scratch resets are allocated before committed values change. Compatible
tensor ingestion avoids host conversion; snapshot isolation still costs device
copies, including history reads. Shared state is copied once at engine creation
and exposed through independent snapshots. This is a correctness contract, not a
performance optimization. DIAMOND's explicit graph edges declare no StateSpec,
so these state snapshots do not add copies to its denoiser path.

See `tests/runtime/test_hardening.py` and the recorded negative control in
`docs/diamond/runtime_hardening.md` at the repository root.
