# Stage 5: configuration, serving interface, generality check

A model is added by **registering it and writing a config**. The `Server` wires registry → model → `Engine` (state, lifecycle) → `Scheduler` (batching) and exposes a small local API. Nothing model-specific lives in the runtime.

```sh
cd needle_implementation
PYTHONPATH=python:apps python apps/stage5_demos.py      # runs all three demos
python -m pytest -q tests/runtime                        # 103 tests, no build needed
```

## Serving API

```python
from needle.runtime import Server, InputPart

server = Server("configs/decoder_demo.yaml")      # path (.yaml/.json), mapping, or DeploymentConfig

rid = server.submit({"prompt": InputPart("number", 2.0), "start": InputPart("number", 0.0)},
                    loop_limits={"decode": 20}, extra={"stop_at": 10.0})
server.poll(rid)            # PENDING | ACTIVE | COMPLETED | FAILED | CANCELLED
server.events(rid)          # request-tagged events: admitted, partial, completed, failed, ...
server.result(rid)          # final value; raises RequestFailed / RequestCancelled / TimeoutError
server.cancel(rid)          # pending: now; active: at the next step boundary
server.try_submit(...)      # None instead of EngineFull under backpressure
```

Two execution modes:
- **Synchronous** (default): `result()` and `pump()` run scheduling rounds on the caller's thread.
- **Background**: `with server.running():` runs rounds on a thread. `submit` / `poll` / `result` / `cancel` are thread-safe, so new requests can arrive from any thread while others are active.

`submit` fills `loop_limits` and `max_steps` from the config's `generation` defaults; per-request values override them. Collecting a result frees the request's retained slot and its event buffer.

## Output events

`OutputEvent(request_id, seq, kind, payload, node, time)`. `kind` is `admitted`, `delayed`, `partial`, `completed`, `failed` or `cancelled`.

- `partial` events come from `Model.stream(request, node, outputs)`. Return a value to emit it after that node commits (the decoder demo streams each token; DIAMOND will stream each frame). Return `None` (default) to emit nothing.
- Each request's buffer holds `serving.event_buffer` events. When it's full the oldest is dropped and counted in `server.dropped_events`. Final results never go through the buffer, so they can't be dropped.

## Registry

```python
from needle.runtime import Model, register_model

@register_model("my_model", description="...")
class MyModel(Model):          # __init__ takes a ModelConfig
    ...
```

Configs refer to models by name; `imports:` lists the modules whose decorators should run. Registering a different class under an existing name is an error; re-importing the same class is not.

## Config

```yaml
model: fusion_demo             # registered name
imports: [stage5_demos]        # modules that register models
checkpoint: null               # passed to the model via ModelConfig.checkpoint
device: cpu                    # cpu | cuda
dtype: float32
placement: {fuse: cpu}         # node -> device; all must equal `device` (single-device runtime)
batch_limits: {fuse: 16}       # node -> max rows per forward
engine:    {max_active: 16, max_pending: 64, max_retained: 64, max_attempts: 1}
scheduler: {max_batch_requests: null, policy: oldest}   # or round_robin
serving:   {event_buffer: 64}
generation: {loop_limits: {refine: 3}, max_steps: null}
extra: {}                      # model-specific, via ModelConfig.extra
```

Unknown keys, bad values, devices other than `cpu`/`cuda`, placement off the deployment device, and placement or batch limits naming unknown nodes are all rejected when the server is built.

## The three demonstrations (exit criterion)

All three live in `apps/stage5_demos.py` with configs in `configs/`. Each is only a registered `Model` plus components; none touches the engine, interpreter or scheduler.

| Demo | Graph | What it verifies |
|---|---|---|
| `fusion_demo` | image + token ids → `image_encoder` ∥ `text_encoder` → `fuse` | Multiple inputs with their own adapters (pixel normalization, tokenization), parallel branches and a join; different-length token lists batch through the `"pad"` rule |
| `decoder_demo` | Walk `encode` → Walk `decode` (loop) with `context` rebound between Walks | Walk transitions, runtime-owned decoder state (`hidden`, bounded `history`), per-request early stop, streamed `partial` tokens |
| `nested_demo` | `rollout` loop containing a `refine` loop | Nested control flow, independent per-request loop limits, streamed frames |

`tests/runtime/test_stage5.py` runs all three servers concurrently in background mode and checks every result against a NumPy recomputation. It also checks streamed tokens against the expected sequence, that different-length texts shared one forward, and that decoders stopped at different steps.

Other tests cover:
- new submissions while long requests are active;
- 12 client threads submitting at once;
- config defaults and per-request overrides;
- poll, cancel, backpressure and timeouts;
- event ordering, tagging, bounds and release;
- failure reporting;
- registry rules, config validation and placement checks.

## Changes outside the new files

- `Engine(on_commit=...)` callback after each committed step (feeds `partial` events).
- `Model.stream(...)` hook (default: no streaming).
- `Component.forward` is no longer abstract: a stateful component may implement only `forward_with_state`.
- **hw4 ops now work on both backends.** `ops_mathematic.py` / `ops_logarithmic.py` used NDArray-only calls (`compact`, `permute`, device-allocated buffers), which broke reshape, transpose, broadcast, stack, flip, dilate and conv under `NEEDLE_BACKEND=np`, the runtime tests' default. Small helpers now pick the right call for either backend, and conv uses a sliding-window einsum on NumPy. Outputs and gradients agree between `np` and `nd` to ~1e-6. hw4 and hw4_extra results on `nd` are unchanged.

## Not in this stage
- Multi-device placement (the config rejects it; the interface is there).
- Network transport (HTTP/gRPC); the server is an in-process API.
