"""Stage 5: registry, configuration, serving interface, generality demos.

Exit criterion: all three demonstrations run through the serving interface
without editing the engine, interpreter or scheduler; they are added only as
registered models (apps/stage5_demos.py) and YAML configs (configs/).
"""
import os
import sys
import threading
import time

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "apps"))

import stage5_demos  # noqa: E402  (registers the demo models)
from needle.runtime import (  # noqa: E402
    REGISTRY, ConfigError, EngineFull, InputPart, ModelConfig, ModelRegistry,
    RequestCancelled, RequestFailed, RequestStatus, Server, load_config,
    register_model,
)

CONFIGS = os.path.join(ROOT, "configs")
IMG = (np.arange(16) * 16).tolist()


def cfg(name, **overrides):
    raw = dict(load_config_raw(name))
    raw.update(overrides)
    return raw


def load_config_raw(name):
    import yaml
    with open(os.path.join(CONFIGS, f"{name}.yaml")) as f:
        return yaml.safe_load(f)


def fusion_inputs(text):
    return {"image": InputPart("image", IMG), "text": InputPart("text", text)}


def fusion_reference(text):
    """Recompute the fusion demo in NumPy from the same fixed weights."""
    model = stage5_demos.FusionDemo(ModelConfig("fusion_demo"))
    w_img = np.random.default_rng(1).standard_normal((16, 4)).astype("float32") * 0.5
    emb = np.random.default_rng(2).standard_normal((32, 4)).astype("float32") * 0.5
    w_f = np.random.default_rng(3).standard_normal((4, 3)).astype("float32") * 0.5
    img = np.tanh((np.asarray(IMG, dtype="float32") / 255.0) @ w_img)
    txt = emb[model.tokenize(text)].mean(axis=0)
    return (np.tanh(img + txt) @ w_f).tolist()


def decoder_reference(prompt, start, stop_at, cap):
    ctx = prompt * np.random.default_rng(4).standard_normal((1, 4)).astype("float32") * 0.25
    hidden, tok, emitted = np.zeros((1, 4), "float32"), start, []
    for _ in range(cap):
        hidden = hidden + ctx
        tok = float(tok + hidden.sum())
        emitted.append(tok)
        if tok >= stop_at:
            break
    return tok, emitted


def nested_reference(x, rollout, refine):
    for _ in range(rollout):
        x = (x + refine) * 2
    return x


# ---------------------------------------------------------------- exit criterion
def test_all_three_demos_run_concurrently_through_the_serving_interface():
    servers = {n: Server(os.path.join(CONFIGS, f"{n}.yaml"))
               for n in ("fusion_demo", "decoder_demo", "nested_demo")}
    texts = ["a cat", "a small grey cat sat on the mat", "dog"]
    decoders = [(1.0, 0.0, 5.0), (2.0, 1.0, 40.0), (0.5, 0.0, 1e9)]
    nests = [(1.0, 2, 3), (0.0, 3, 1), (2.0, 1, 4)]
    for s in servers.values():
        s.start()
    try:
        f_ids = [servers["fusion_demo"].submit(fusion_inputs(t)) for t in texts]
        d_ids = [servers["decoder_demo"].submit(
            {"prompt": InputPart("n", p), "start": InputPart("n", st)},
            extra={"stop_at": stop}, loop_limits={"decode": 20}) for p, st, stop in decoders]
        n_ids = [servers["nested_demo"].submit({"x": InputPart("n", x)},
                                               loop_limits={"rollout": r, "refine": k})
                 for x, r, k in nests]
        for rid, t in zip(f_ids, texts):
            assert servers["fusion_demo"].result(rid, timeout=20) == pytest.approx(fusion_reference(t), abs=1e-5)
        for rid, (p, st, stop) in zip(d_ids, decoders):
            # events() is a snapshot; result() frees its buffer. Wait for the
            # background request to finish before snapshotting, then collect.
            deadline = time.monotonic()+20
            while servers["decoder_demo"].poll(rid) in (RequestStatus.PENDING, RequestStatus.ACTIVE):
                assert time.monotonic() < deadline, "decoder request did not finish"
                time.sleep(.001)
            events = servers["decoder_demo"].events(rid, clear=False)
            value = servers["decoder_demo"].result(rid, timeout=20)
            ref, emitted = decoder_reference(p, st, stop, 20)
            assert value == pytest.approx(ref, abs=1e-4)
            assert [e.payload for e in events if e.kind == "partial"] == pytest.approx(emitted, abs=1e-4)
        for rid, (x, r, k) in zip(n_ids, nests):
            assert servers["nested_demo"].result(rid, timeout=20) == pytest.approx(nested_reference(x, r, k))
    finally:
        for s in servers.values():
            s.stop()
    # requests were batched: the three different-length texts shared forwards
    traces = list(servers["fusion_demo"].scheduler.traces)
    assert max(t.size for t in traces if t.node == "text_encoder") == 3
    # decoders stopped early at different steps (state + stop signal per request)
    steps = [decoder_reference(p, st, stop, 20)[1] for p, st, stop in decoders]
    assert len({len(s) for s in steps}) == 3


def test_new_submissions_while_previous_requests_are_active():
    server = Server(os.path.join(CONFIGS, "nested_demo.yaml"))
    with server.running():
        first = server.submit({"x": InputPart("n", 0.0)}, loop_limits={"rollout": 12, "refine": 12})
        while server.poll(first) is RequestStatus.PENDING:
            pass
        late = [server.submit({"x": InputPart("n", float(i))}, loop_limits={"rollout": 1, "refine": 1})
                for i in range(3)]
        # the short late requests finish while the long one is still going
        assert [server.result(r, timeout=20) for r in late] == [(i + 1) * 2 for i in range(3)]
        assert server.result(first, timeout=20) == nested_reference(0.0, 12, 12)


def test_submissions_from_many_threads():
    server = Server(os.path.join(CONFIGS, "nested_demo.yaml"))
    results, errors = {}, []

    def client(i):
        try:
            rid = server.submit({"x": InputPart("n", float(i))}, loop_limits={"rollout": 2, "refine": i % 3 + 1})
            results[i] = server.result(rid, timeout=30)
        except Exception as err:  # pragma: no cover - reported below
            errors.append(err)

    with server.running():
        threads = [threading.Thread(target=client, args=(i,)) for i in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert not errors
    assert results == {i: nested_reference(float(i), 2, i % 3 + 1) for i in range(12)}


# ---------------------------------------------------------------- serving API
def test_generation_defaults_come_from_config_and_requests_override_them():
    server = Server(os.path.join(CONFIGS, "nested_demo.yaml"))  # rollout 4, refine 2
    a = server.submit({"x": InputPart("n", 1.0)})
    b = server.submit({"x": InputPart("n", 1.0)}, loop_limits={"refine": 5})
    assert server.result(a) == nested_reference(1.0, 4, 2)
    assert server.result(b) == nested_reference(1.0, 4, 5)


def test_poll_cancel_and_backpressure():
    server = Server(cfg("nested_demo", engine={"max_active": 1, "max_pending": 1}))
    a = server.submit({"x": InputPart("n", 0.0)})
    assert server.poll(a) is RequestStatus.PENDING
    assert server.try_submit({"x": InputPart("n", 0.0)}) is None
    with pytest.raises(EngineFull):
        server.submit({"x": InputPart("n", 0.0)})
    server.pump(max_rounds=2)
    assert server.poll(a) is RequestStatus.ACTIVE
    b = server.submit({"x": InputPart("n", 5.0)})
    assert server.cancel(b)
    with pytest.raises(RequestCancelled):
        server.result(b)
    assert server.result(a) == nested_reference(0.0, 4, 2)
    with pytest.raises(KeyError):
        server.poll(a)  # collected


def test_events_are_request_tagged_ordered_and_bounded():
    server = Server(cfg("decoder_demo", serving={"event_buffer": 4}))
    rid = server.submit({"prompt": InputPart("n", 0.1), "start": InputPart("n", 0.0)},
                        loop_limits={"decode": 10})
    other = server.submit({"prompt": InputPart("n", 1.0), "start": InputPart("n", 0.0)},
                          loop_limits={"decode": 2})
    server.pump()
    events = server.events(rid)
    assert len(events) == 4 and all(e.request_id == rid for e in events)
    assert [e.seq for e in events] == sorted(e.seq for e in events)
    assert events[-1].kind == "completed"
    assert server.dropped_events[rid] > 0
    assert {e.request_id for e in server.events(other)} == {other}
    server.result(rid)
    assert server.events(rid) == []  # buffer released with the result


def test_failed_request_reports_error_event_and_raises():
    server = Server(os.path.join(CONFIGS, "fusion_demo.yaml"))
    bad = server.submit({"image": InputPart("image", [1, 2, 3]), "text": InputPart("text", "x")})
    good = server.submit(fusion_inputs("a cat"))
    server.pump()
    kinds = [e.kind for e in server.events(bad, clear=False)]
    assert kinds[-1] == "failed"
    with pytest.raises(RequestFailed, match="16 pixels"):
        server.result(bad)
    assert server.result(good) == pytest.approx(fusion_reference("a cat"), abs=1e-5)


def test_result_timeout_in_background_mode():
    server = Server(cfg("nested_demo", engine={"max_active": 1}))
    with server.running():
        slow = server.submit({"x": InputPart("n", 0.0)}, loop_limits={"rollout": 16, "refine": 16})
        queued = server.submit({"x": InputPart("n", 0.0)})
        with pytest.raises(TimeoutError):
            server.result(queued, timeout=0.0)
        server.result(slow, timeout=30)
        server.result(queued, timeout=30)


# ---------------------------------------------------------------- registry
def test_registry_registration_and_errors():
    reg = ModelRegistry()

    @register_model("tiny", registry=reg, defaults={"x": 1})
    class Tiny(stage5_demos.NestedDemo):
        pass

    assert "tiny" in reg and reg.get("tiny").defaults == {"x": 1}
    assert isinstance(reg.create(ModelConfig("tiny")), Tiny)
    with pytest.raises(ValueError, match="already registered"):
        reg.register("tiny", stage5_demos.FusionDemo)
    with pytest.raises(KeyError, match="unknown model"):
        reg.create(ModelConfig("nope"))
    reg.register("liar", lambda c: object())
    with pytest.raises(TypeError):
        reg.create(ModelConfig("liar"))
    assert {"fusion_demo", "decoder_demo", "nested_demo"} <= set(REGISTRY.names())


# ---------------------------------------------------------------- config
def test_yaml_and_json_configs_load():
    c = load_config(os.path.join(CONFIGS, "fusion_demo.yaml"))
    assert c.model.model_id == "fusion_demo" and c.model.batch_limits["fuse"] == 16
    assert c.engine.max_active == 16 and c.serving.event_buffer == 64
    assert load_config({"model": "nested_demo", "device": "cpu"}).engine.max_active == 8


@pytest.mark.parametrize("raw,error", [
    ({}, "needs a `model`"),
    ({"model": "x", "bogus": 1}, "unknown config keys"),
    ({"model": "x", "device": "tpu"}, "device must be"),
    ({"model": "x", "engine": {"max_active": 0}}, "invalid engine"),
    ({"model": "x", "engine": {"nope": 1}}, "unknown engine keys"),
    ({"model": "x", "scheduler": {"policy": "random"}}, "invalid scheduler"),
    ({"model": "x", "batch_limits": {"n": 0}}, "positive int"),
    ({"model": "x", "generation": {"temp": 1}}, "unknown generation"),
])
def test_invalid_configs_are_rejected(raw, error):
    with pytest.raises(ConfigError, match=error):
        load_config(raw)


def test_placement_and_batch_limits_are_validated_against_model_nodes():
    with pytest.raises(ConfigError, match="off the deployment device"):
        Server(cfg("fusion_demo", placement={"fuse": "cuda"}))
    with pytest.raises(ConfigError, match="unknown nodes"):
        Server(cfg("fusion_demo", placement={"ghost": "cpu"}))
    with pytest.raises(ConfigError, match="batch_limits name unknown"):
        Server(cfg("fusion_demo", batch_limits={"ghost": 2}))
    server = Server(cfg("fusion_demo", placement={"fuse": "cpu"}, batch_limits={"fuse": 2}))
    assert server.engine.store.get("fuse").max_batch_rows == 2
