"""Stage 1 exit criterion: two small Needle components with different inputs run
through the same component interface (plus the interface pieces around it).

Only ops implemented in this repo are used (EWiseAdd/EWiseMul/AddScalar/MulScalar).
"""
import threading

import numpy as np
import pytest

import needle as ndl
from needle.runtime import (
    Component,
    ComponentStore,
    GenerationSettings,
    InputPart,
    Model,
    ModelConfig,
    Request,
    StateSpec,
    TensorBundle,
    WalkStep,
    inference_mode,
    is_inference,
    to_tensor,
)

EMBED = np.arange(5 * 3, dtype="float32").reshape(5, 3) / 10.0  # vocab 5, dim 3


class SquareGain(Component):
    """y = x*x*gain + offset on float vectors [B, 4]."""

    def __init__(self, gain, offset):
        self.gain, self.offset = gain, offset

    def forward(self, tensors, metas):
        x = tensors["x"]
        return {"y": (x * x) * self.gain + self.offset}


class EmbedMix(Component):
    """h = e + e*e on token embeddings [B, 3] (different input name and width)."""

    def forward(self, tensors, metas):
        e = tensors["emb"]
        return {"h": e + e * e}


class ToyModel(Model):
    nodes = ("vec", "tok")

    def declare_graph(self):
        return {"vec": [], "tok": []}

    def declare_state(self):
        return [StateSpec("scratch", owner="vec", shape=(4,), capacity=8)]

    def create_component(self, node, device, dtype):
        return SquareGain(2.0, 0.5) if node == "vec" else EmbedMix()

    def process_input(self, request):
        if "x" in request.inputs:
            x = np.asarray(request.input("x").payload, dtype="float32")
            return TensorBundle({"x": to_tensor(x, dtype="float32")})
        ids = np.asarray(request.input("tokens").payload)
        return TensorBundle({"emb": to_tensor(EMBED[ids], dtype="float32")}, {"n": len(ids)})

    def select_walks(self, request):
        return [WalkStep("vec" if "x" in request.inputs else "tok")]


def make_model():
    return ToyModel(ModelConfig(model_id="toy", batch_limits={"vec": 3}))


def vec_request(rows):
    return Request("toy", {"x": InputPart("vector", rows)}, outputs=("y",))


def tok_request(ids):
    return Request("toy", {"tokens": InputPart("text", ids)}, outputs=("h",))


def prepared(model, comp, req):
    return comp.prepare_inputs(req.request_id, model.process_input(req))


def ref_vec(x):
    x = np.asarray(x, dtype="float32")
    return x * x * 2.0 + 0.5


def ref_tok(ids):
    e = EMBED[ids]
    return e + e * e


# ---------------------------------------------------------------- exit criterion
def test_two_components_different_inputs_same_interface():
    model = make_model()
    store = ComponentStore(model)
    cases = [
        ("vec", vec_request([[1, 2, 3, 4]]), "y", ref_vec([[1, 2, 3, 4]])),
        ("tok", tok_request([[0, 2, 4]]), "h", ref_tok([[0, 2, 4]])),
    ]
    for node, req, out_name, expected in cases:
        comp = store.get(node)
        (out,) = comp.execute([prepared(model, comp, req)])
        np.testing.assert_allclose(out[out_name].numpy(), expected, rtol=1e-6)
    assert set(store.loaded_nodes()) == {"vec", "tok"}


def test_batched_matches_isolated_and_preserves_row_order():
    model = make_model()
    comp = ComponentStore(model).get("vec")
    reqs = [vec_request([[1, 2, 3, 4]]), vec_request([[0, 1, 0, 1], [2, 2, 2, 2]])]
    group = [prepared(model, comp, r) for r in reqs]
    assert comp.can_batch(group)
    batched = comp.execute(group)
    for req, out in zip(reqs, batched):
        solo = comp.execute([prepared(model, comp, req)])[0]
        np.testing.assert_array_equal(out["y"].numpy(), solo["y"].numpy())
    assert [o["y"].shape[0] for o in batched] == [1, 2]
    swapped = comp.execute(list(reversed(group)))
    np.testing.assert_array_equal(swapped[1]["y"].numpy(), batched[0]["y"].numpy())


def test_incompatible_requests_are_not_batched():
    model = make_model()
    comp = ComponentStore(model).get("vec")
    a = prepared(model, comp, vec_request([[1, 2, 3, 4]]))
    b = prepared(model, comp, vec_request([[1, 2, 3]]))  # different width
    assert not comp.can_batch([a, b])
    with pytest.raises(ValueError, match="not batch-compatible"):
        comp.execute([a, b])


def test_batch_row_limit_from_config():
    model = make_model()  # batch_limits vec=3
    comp = ComponentStore(model).get("vec")
    group = [prepared(model, comp, vec_request([[1, 1, 1, 1]])) for _ in range(4)]
    assert comp.max_batch_rows == 3
    assert comp.can_batch(group[:3])
    assert not comp.can_batch(group)


# ------------------------------------------------------ device / dtype / inference
def test_outputs_carry_no_autograd_history_and_respect_dtype():
    model = make_model()
    comp = ComponentStore(model).get("vec")
    (out,) = comp.execute([prepared(model, comp, vec_request([[1, 2, 3, 4]]))])
    y = out["y"]
    assert y.requires_grad is False and y.op is None and y.inputs == []
    assert str(y.dtype) == "float32" and y.device == ndl.cpu()
    assert not is_inference()
    with inference_mode():
        assert is_inference()
        with inference_mode():
            assert is_inference()
        assert is_inference()
    assert not is_inference()


# -------------------------------------------------------------- weight sharing
def test_component_built_once_and_shared_across_requests_and_threads():
    model = make_model()
    store = ComponentStore(model)
    got = []
    threads = [threading.Thread(target=lambda: got.append(store.get("vec"))) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len({id(c) for c in got}) == 1
    assert store.build_counts["vec"] == 1
    assert store.get("vec") is got[0]
    with pytest.raises(KeyError):
        store.get("nope")


def test_config_holds_no_weights_or_device_state():
    cfg = ModelConfig(model_id="toy", checkpoint="ckpt.bin", device="cpu", dtype="float32")
    assert not any(isinstance(v, (ndl.Tensor, Component)) for v in vars(cfg).values())
    with pytest.raises(Exception):
        cfg.dtype = "float16"  # frozen


# ------------------------------------------------- request / bundle / validation
def test_bundle_keeps_tensors_separate_from_meta():
    t = to_tensor(np.zeros((1, 2), dtype="float32"))
    TensorBundle({"a": t}, {"steps": 3, "tags": ["x", "y"]})
    with pytest.raises(TypeError):
        TensorBundle({"a": t}, {"bad": t})
    with pytest.raises(TypeError):
        TensorBundle({"a": np.zeros(2)})
    with pytest.raises(ValueError):
        TensorBundle({"a": t}, {"a": 1})
    b = TensorBundle({"a": t, "b": t}).select(["a"])
    assert b.names() == ("a",)
    with pytest.raises(KeyError):
        b.select(["zzz"])


def test_request_fields_and_validation():
    r1, r2 = vec_request([[1, 2, 3, 4]]), vec_request([[1, 2, 3, 4]])
    assert r1.request_id != r2.request_id and r1.model_id == "toy"
    assert r1.outputs == ("y",) and r1.modalities() == ("vector",)
    with pytest.raises(KeyError):
        r1.input("missing")
    with pytest.raises(TypeError):
        Request("toy", {"x": [[1]]})
    with pytest.raises(ValueError):
        Request("", {})
    with pytest.raises(ValueError):
        GenerationSettings(loop_limits={"denoise": 0})
    model = make_model()
    model.validate_request(r1)
    with pytest.raises(ValueError):
        model.validate_request(Request("other", {}))
    caps = model.loop_caps(Request("toy", {}, settings=GenerationSettings(loop_limits={"d": 3})))
    assert caps == {"d": 3}


def test_model_interface_declarations():
    model = make_model()
    assert model.nodes == ("vec", "tok")
    assert model.select_walks(tok_request([[1]])) == [WalkStep("tok")]
    assert model.declare_state()[0].capacity == 8
    out = TensorBundle({"y": to_tensor(np.ones((1, 1), dtype="float32"))})
    assert model.postprocess(vec_request([[1, 2, 3, 4]]), out) is out


def test_forward_row_mismatch_is_caught():
    class Bad(Component):
        def forward(self, tensors, metas):
            return {"y": to_tensor(np.zeros((1, 1), "float32"))}  # 1 row for a 2-row batch

    comp = Bad()
    group = [
        comp.prepare_inputs(f"r{i}", TensorBundle({"x": to_tensor(np.ones((1, 2), "float32"))}))
        for i in range(2)
    ]
    with pytest.raises(ValueError, match="rows"):
        comp.execute(group)
