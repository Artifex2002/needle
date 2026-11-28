"""The validation harness passes on a correct model and catches planted bugs."""
import numpy as np
import pytest

import needle as ndl
from needle import ops
from needle.harness import ModelSpec, ValidationConfig, difference, toy_spec, validate
from needle.harness.toy import Commit, Denoise, ToyRollout, toy_request
from needle.runtime import (
    Component, Engine, EngineLimits, GenerationSettings, Graph, GraphNode, InputPart, Model,
    ModelConfig, Request, RequestCancelled, TensorBundle, Walk, WalkStep, to_tensor,
)

FAST = ValidationConfig(n_requests=10, memory_waves=5)


def names(report):
    return {r.name for r in report.failures()}


# --------------------------------------------------------------- a correct model
def test_toy_model_passes_every_check():
    report = validate(toy_spec(), FAST)
    assert report.passed, report.format()
    assert len(report.results) >= 15
    assert any(r.name.startswith("bounded_memory") for r in report.results)


def test_report_serializes_and_formats():
    report = validate(toy_spec(), FAST, only=["batched_equals_isolated"])
    d = report.to_dict()
    assert d["passed"] and {r["name"] for r in d["results"]} == {
        "batched_equals_isolated[engine]", "batched_equals_isolated[scheduler]"}
    assert "PASS" in report.format()


def test_unknown_check_name_is_rejected():
    with pytest.raises(ValueError):
        validate(toy_spec(), FAST, only=["no_such_check"])


def test_scheduler_really_batches_in_the_toy_run():
    report = validate(toy_spec(), ValidationConfig(n_requests=10, require_batching=True),
                      only=["batched_equals_isolated"])
    assert report.passed, report.format()


# ------------------------------------------------------------- planted bugs (negative)
class CoupledDenoise(Denoise):
    """Bug: each row is perturbed by the batch mean, so results depend on who shares the batch."""

    def forward(self, t, metas):
        out = super().forward(t, metas)["next"].numpy()
        return {"next": to_tensor(out + 0.1 * out.mean(axis=0, keepdims=True))}


class LeakyCommit(Commit):
    """Bug: keeps history on the component instead of runtime-owned per-request state."""

    def __init__(self):
        self.seen = []

    def forward_with_state(self, t, metas, states):
        out = super().forward_with_state(t, metas, states)
        frame = out["frame"].numpy()
        self.seen.append(frame.sum())
        return {"frame": to_tensor(frame + 1e-3 * len(self.seen))}


class HoardingDenoise(Denoise):
    """Bug: retains every output tensor forever."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.hoard = []

    def forward(self, t, metas):
        out = super().forward(t, metas)
        self.hoard.append(out["next"])
        return out


def variant(component_for):
    class Variant(ToyRollout):
        def create_component(self, node, device, dtype):
            return component_for(self, node, device) or super().create_component(node, device, dtype)

    spec = toy_spec()
    spec.model_factory = lambda: Variant(8, "cpu")
    return spec


def test_catches_batch_coupling():
    spec = variant(lambda m, node, dev: CoupledDenoise(m.dim, dev) if node == "denoise_step" else None)
    report = validate(spec, FAST, only=["batched_equals_isolated", "order_invariance"])
    assert "batched_equals_isolated[scheduler]" in names(report)
    assert "batched_equals_isolated[engine]" not in names(report)  # one row per forward: no coupling


def test_catches_state_kept_outside_the_runtime():
    spec = variant(lambda m, node, dev: LeakyCommit() if node == "commit" else None)
    report = validate(spec, FAST, only=["batched_equals_isolated", "matches_reference"])
    assert not report.passed
    assert any(n.startswith("batched_equals_isolated") for n in names(report))


def test_catches_retained_autograd_history():
    report = validate(toy_spec(requires_grad=True), FAST, only=["no_autograd_history"])
    assert {"no_autograd_history[engine]", "no_autograd_history[scheduler]"} <= names(report)
    assert "autograd" in report.failures()[0].detail


def test_catches_unbounded_tensor_growth():
    spec = variant(lambda m, node, dev: HoardingDenoise(m.dim, dev) if node == "denoise_step" else None)
    report = validate(spec, FAST, only=["bounded_memory"])
    assert any(n.startswith("bounded_memory") for n in names(report)), report.format()
    assert "leak" in report.failures()[0].detail


def test_catches_wrong_handwritten_reference():
    spec = toy_spec()
    good = spec.reference
    spec.reference = lambda r: [v + 0.01 for v in good(r)]
    report = validate(spec, FAST, only=["matches_reference"])
    assert names(report) == {"matches_reference"}


def test_a_crashing_model_is_reported_not_raised():
    spec = toy_spec()
    spec.model_factory = lambda: (_ for _ in ()).throw(RuntimeError("cannot build"))
    report = validate(spec, FAST)
    assert not report.passed and report.results[0].name == "setup"


# ------------------------------------------------------------------- the harness helpers
def test_difference_compares_structures_with_tolerance():
    assert difference([1.0, 2.0], [1.0, 2.0 + 1e-9]) is None
    assert "differ" in difference({"a": 1}, {"b": 1})
    assert "length" in difference([1, 2], [1, 2, 3])
    assert "max abs diff" in difference([1.0], [1.5])
    assert difference(to_tensor([[1.0]]), np.array([[1.0]])) is None


# --------------------------------------------- regression: bug the harness found in the engine
def test_cancelling_a_pending_request_with_ndarray_payloads():
    """deque.remove() compared Requests with ==, which raised for ndarray payloads."""
    engine = Engine(ToyRollout(), limits=EngineLimits(max_active=1))
    reqs = [toy_request(i, {"rollout": 1, "denoise": 1}) for i in range(3)]
    for r in reqs:
        engine.submit(r)
    engine.admit()  # reqs[0] active; reqs[1], reqs[2] pending
    assert engine.cancel(reqs[2].request_id)  # compares against reqs[1] first
    assert engine.cancel(reqs[1].request_id)
    engine.run_until_idle()
    assert engine.result(reqs[0].request_id)
    with pytest.raises(RequestCancelled):
        engine.result(reqs[1].request_id)


class DroppyToy(ToyRollout):
    """Bug: a shared counter makes ``stream`` swallow every 5th frame (ordering-dependent)."""

    calls = 0

    def stream(self, request, node, outputs):
        out = super().stream(request, node, outputs)
        if out is not None:
            DroppyToy.calls += 1
            if DroppyToy.calls % 5 == 0:
                return None
        return out


def test_catches_dropped_streamed_outputs():
    spec = toy_spec()
    DroppyToy.calls = 0
    spec.model_factory = lambda: DroppyToy(8, "cpu")
    report = validate(spec, FAST, only=["streamed_outputs_match"])
    assert names(report), report.format()
    assert "dropped or duplicated" in report.failures()[0].detail or "differs" in report.failures()[0].detail


# --------------------------------------------- untested must not look like passed
class _OneShotNode(Component):
    def forward(self, tensors, metas):
        return {"y": tensors["x"] * 2}


class OneShot(Model):
    """Finishes in one component call: no loops, no streams, nothing left mid-run."""

    def __init__(self):
        super().__init__(ModelConfig("one_shot"))

    @property
    def nodes(self):
        return ("double",)

    def declare_graph(self):
        return Graph([Walk("run", GraphNode("double", ("x",), ("y",)), {"y": "y"})])

    def create_component(self, node, device, dtype):
        return _OneShotNode()

    def process_input(self, request):
        value = np.full((1, 2), request.input("x").payload, dtype="float32")
        return TensorBundle({"x": ndl.Tensor(value, requires_grad=False)})

    def select_walks(self, request):
        return [WalkStep("run")]

    def postprocess(self, request, outputs):
        return outputs["y"]


def one_shot_spec():
    return ModelSpec("one_shot", OneShot, lambda i, limits: Request(
        "one_shot", {"x": InputPart("number", float(i))}, request_id=f"one-{i}"))


def test_checks_that_exercise_nothing_are_reported_as_skipped():
    report = validate(one_shot_spec(), ValidationConfig(n_requests=8))
    assert report.passed, report.format()
    assert {r.name for r in report.skips()} == {
        "matches_reference", "mixed_limits_independent[scheduler]",
        "staggered_arrivals[scheduler]", "streamed_outputs_match[engine]",
        "streamed_outputs_match[scheduler]"}
    text = report.format()
    assert "[SKIP]" in text and "skipped (not tested)" in text
    assert f"{len(report.results) - 5}/{len(report.results) - 5} checks passed" in text


def test_one_step_models_still_get_cancellation_tested():
    report = validate(one_shot_spec(), ValidationConfig(n_requests=8), only=["cancellation_cleanup"])
    assert report.passed and not report.skips(), report.format()
