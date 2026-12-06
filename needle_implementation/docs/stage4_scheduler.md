# Stage 4: batching and continuous scheduling

`needle.runtime.Scheduler` drives the Stage 3 `Engine`. Each round it lets new requests in, picks one component node fairly, and runs that node's compatible ready tasks as **one batched Needle forward**. Requests on different Walks, at different loop iterations, or that arrived at different times share a forward whenever the component says they're compatible.

```python
from needle.runtime import Engine, EngineLimits, Scheduler, SchedulerConfig

engine = Engine(model, limits=EngineLimits(max_active=32))
sched = Scheduler(engine, SchedulerConfig(max_batch_requests=16, policy="oldest"))
rid = sched.submit(request)          # or sched.try_submit(request) -> None when full
sched.run_until_idle()               # or sched.step() for one round
value = engine.result(rid)
print(sched.summary())               # batch sizes, queue wait, occupancy, per-node counts
```

## One round

1. **Admit.** `engine.admit()` lets pending requests in, refilling slots freed by finished requests. Arrivals between rounds join the next round.
2. **Queue.** `engine.ready_tasks()` lists ready work across all active requests. Tasks are queued per component node, and each remembers when it first became ready.
3. **Pick a node.** With `policy="oldest"` (default), the node whose oldest ready task has waited longest; no queue starves. With `"round_robin"`, nodes in turn.
4. **Group.** `engine.prepare(...)` prepares only that node's tasks. Each carries the component's `batch_key`. The batch takes the oldest task's group and fills it in age order while `Component.can_batch` (including `max_batch_rows`) and `max_batch_requests` allow.
5. **Run.** `engine.execute_prepared(batch)`: collate → one forward → split → commit per request (Stage 3 rules: nothing commits if the forward fails).

The scheduler keeps no request state and never touches cursors or state stores.

## What decides whether requests share a forward

| Mechanism | Owner | Default |
|---|---|---|
| `Component.batch_key(prepared)` | Component | Same tensor names, trailing shapes and dtypes |
| `Component.can_batch(group)` | Component | Equal keys, total rows ≤ `max_batch_rows` |
| `Component.max_batch_rows` | Config (`ModelConfig.batch_limits[node]`) | Unlimited |
| `SchedulerConfig.max_batch_requests` | Deployment | Unlimited |

Model-specific rules go in `batch_key`. For example, DIAMOND can include the denoising step in the key for homogeneous-step batching, then drop it once rows carry their own `sigma` / `next_sigma`. The scheduler stays generic.

## Collation rules for adapters

`Component.stacking` maps an input name to a rule:

- `"concat"` (default): concatenate along the batch axis.
- `"pad"`: pad axis 1 to the longest request and add a `<name>_mask` input of shape `(rows, max_len)` (1 = real, 0 = padding). Axis 1 is left out of the default `batch_key`, so different lengths batch together.

`Component.unpad_outputs = {"y": "tokens"}` trims output `y` back to each request's original `tokens` length when splitting. Row-to-request mapping is stable: batch rows follow the batch order, and `split_outputs` returns results in that order.

`concat_rows`, `split_rows`, `pad_rows` and `unpad` (`runtime/device.py`) now run on the tensors' own backend. On NDArray they allocate on the device and copy by slice, with no host round trip.

## Bounds and backpressure

| Limit | Effect |
|---|---|
| `EngineLimits.max_pending` | `submit` raises `EngineFull`; `try_submit` returns `None` |
| `EngineLimits.max_active` | Others wait in pending; admitted as slots free up |
| `EngineLimits.max_retained` | Admission pauses until results are collected |
| `max_batch_rows`, `max_batch_requests` | A batch never exceeds them; the rest wait for the next round |
| `SchedulerConfig.trace_limit` | Trace buffer is bounded |

## Tracing (for Varun's benchmark harness)

Every round appends a `BatchTrace` to `sched.traces`:

| Field | Meaning |
|---|---|
| `round`, `node` | Round number and the chosen component |
| `request_ids`, `iterations` | Batch members and each one's loop position |
| `rows`, `max_rows`, `occupancy` | Batch rows, the row cap, `rows / max_rows` |
| `queue_wait` | Per member: seconds from first ready to selection |
| `exec_time` | Collate + forward + split + commit time |
| `committed`, `admitted` | Requests that committed this round; requests admitted this round |
| `ready_queues`, `active`, `pending` | Queue lengths and engine load at selection time |

`sched.summary()` aggregates them. `Scheduler(engine, clock=...)` accepts any clock; benchmarks on CUDA should synchronize the device inside it.

## Tests

`tests/runtime/test_stage4.py` covers:
- **Exit criterion:** requests on two Walks, with different loop limits, share forwards across paths and loop iterations, finish at different rounds, and match isolated results.
- Incompatible shapes kept apart; row and request limits.
- Arrivals and refill between rounds; backpressure.
- Oldest-first not starving a late queue, checked against a starving policy as contrast.
- Round-robin; trace contents.
- Stateful requests (Stage 3 `Counter`) batched by the scheduler matching isolated runs.
- Padding/masks/unpadding; device-native concat/split.

Deliberately removing batching, the row limit, the request cap, or per-round admission makes these tests fail. All 84 runtime tests pass on `NEEDLE_BACKEND=np` and `nd`.

## Deferred
- Freeing cursor intermediates after their last consumer within a Walk (a Stage 3 follow-up). It changes the Stage 2 interpreter's internals, so it's best done with Ashutosh, ideally once DIAMOND shows how much memory it actually costs.
- Concurrent execution of independent ready nodes (e.g. on CUDA streams): rounds run one forward at a time.

## Declined preparation and fairness

Selection now uses the oldest *executable* row. A fully declined node cannot
block a ready peer, and a declined old head cannot donate its age to younger
executable rows. Raw queue-head timestamps bound how far oldest-first must look:
the common non-declined case prepares only the selected node. Round robin skips
fully declined nodes within its round. Declined rows retain their original age
and retry on later rounds; a permanently blocked workload still needs a caller
round limit or an external readiness change. Traces record one selection per
round, including an empty selection when all rows decline.
