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

`step()` is a placeholder scheduler: it runs one task at a time, round-robin across requests. Stage 4 replaces it using two calls:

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

### Varun: Stages 4–5

1. **Check the engine boundary before building on it.** Read the "Scheduler boundary" section above. If `ready_tasks()` / `execute(tasks)` / `admit()` don't give the scheduler what it needs, raise it now; changing them later means touching Stage 3 and Stage 4 together.
2. **Stage 4 scheduler.** Replace `Engine.step()` with a real scheduler that, each round:
   - calls `admit()` so new arrivals get in between steps;
   - groups `ready_tasks()` by `Task.node` and the component's `batch_key`;
   - picks a group fairly across nodes/queues, caps it at `max_batch_rows`, and calls `execute(group)`.
   
   Keep the scheduler outside `engine.py` (e.g. `runtime/scheduler.py`) so the engine stays policy-free.
3. **Native concat.** `runtime/device.py` `concat_rows` / `split_rows` copy through NumPy on every batched forward. Replace them with a Needle op before any Stage 9 timing.
4. **Tracing.** Record queue wait, chosen node, batch membership and execution time per round (`on_event` already reports `step`, `declined`, etc.).
5. **Stage 4 exit test.** Requests on different graph paths and loop iterations batch together when compatible and finish independently; batched results equal `step()`-driven results.
6. **Stage 5.** Wrap the engine as the serving layer: `submit` → `Engine.submit`, `poll` → `Engine.status`, `result` → `Engine.result`, `cancel` → `Engine.cancel`; output events from `on_event`. Then the registry, config YAML and the three demos.

### Ashutosh: DIAMOND (Track A in `docs/plan.md`)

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
- Batching policy, fairness across queues, refill and tracing (Stage 4, Varun).
- Serving API, registry, config (Stage 5, Varun).
- Growing caches and recurrent state beyond bounded histories: the `StateSpec` / `StateHandle` interface leaves room for them.
