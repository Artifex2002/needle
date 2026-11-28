"""A small model shaped like the real target (DIAMOND), for building tooling now.

    rollout loop ("rollout", one iteration per frame)
        denoise loop ("denoise", batchable, stateless)
        commit node  (stateful: bounded history of past frames, emits a frame)

It uses real Needle ops (matmul, tanh, reductions), runtime-owned state, nested
loops with per-request limits and streamed partial outputs, so every part of the
harness is exercised. :func:`toy_spec` returns the :class:`ModelSpec`, including
a handwritten implementation that does not touch the runtime.
"""
from typing import Any, Mapping

import numpy as np

import needle as ndl
from needle import ops
from needle.runtime import (
    Component, Graph, GraphNode, InputPart, Loop, Model, ModelConfig, Request,
    GenerationSettings, Sequential, TensorBundle, Walk, WalkStep, concat_rows,
    split_rows, to_tensor,
)
from needle.runtime.model import StateSpec

from .spec import ModelSpec

MODEL_ID = "toy_rollout"
HISTORY = 3


def weights(dim: int, seed: int = 7) -> np.ndarray:
    return (np.random.default_rng(seed).standard_normal((dim, dim)) * 0.3).astype("float32")


def denoise_step(x, w):
    """x <- 0.5 * tanh(x @ w) + 0.5 * x   (one 'denoise' iteration)"""
    return ops.tanh(x @ w) * 0.5 + x * 0.5


class Denoise(Component):
    def __init__(self, dim, device, requires_grad=False):
        self.w = ndl.Tensor(weights(dim), device=device, dtype="float32", requires_grad=requires_grad)

    def forward(self, t, metas):
        return {"next": denoise_step(t["x"], self.w)}


class Commit(Component):
    """frame = 0.5 * x + 0.5 * mean(last HISTORY frames incl. this one). Stateful."""

    def forward_with_state(self, t, metas, states):
        rows = split_rows(t["x"], [1] * len(states))
        frames = []
        for x, handle in zip(rows, states):
            handle.append("history", x)
            hist = handle.history_tensor("history")             # (k, 1, dim)
            k = int(hist.shape[0])
            mean = hist.sum(axes=(0,)).reshape(tuple(x.shape)) * (1.0 / k)
            frames.append(x * 0.5 + mean * 0.5)
        return {"frame": concat_rows(frames)}


class ToyRollout(Model):
    def __init__(self, dim=8, device="cpu", requires_grad=False):
        super().__init__(ModelConfig(MODEL_ID, device=device))
        self.dim = dim
        self.requires_grad = requires_grad

    @property
    def nodes(self):
        return ("denoise_step", "commit")

    def declare_graph(self):
        denoise = Loop("denoise", GraphNode("denoise_step", ["x"], ["next"]), 64,
                       carry={"next": "x"}, outputs={"refined": "next"})
        rollout = Loop("rollout", Sequential([
            denoise, GraphNode("commit", {"x": "refined"}, {"frame": "frame"}),
        ]), 64, carry={"frame": "x"}, outputs={"final": "frame"})
        return Graph([Walk("rollout", rollout, {"final": "final"})])

    def declare_state(self):
        return [StateSpec("history", owner="commit", shape=(1, self.dim), capacity=HISTORY)]

    def create_component(self, node, device, dtype):
        if node == "denoise_step":
            return Denoise(self.dim, device, self.requires_grad)
        return Commit()

    def process_input(self, request):
        x = np.asarray(request.input("x").payload, dtype="float32").reshape(1, self.dim)
        return TensorBundle({"x": to_tensor(x, self.config.device)})

    def select_walks(self, request):
        return [WalkStep("rollout")]

    def stream(self, request, node, outputs):
        return outputs["frame"].numpy().ravel().tolist() if node == "commit" else None

    def postprocess(self, request, outputs):
        return outputs["final"].numpy().ravel().tolist()


def handwritten(request: Request, dim: int, device="cpu", emit=None, evaluated=None) -> Any:
    """The same computation written directly in Needle, with no runtime."""
    w = to_tensor(weights(dim), device)
    x = to_tensor(np.asarray(request.input("x").payload, dtype="float32").reshape(1, dim), device)
    limits = request.settings.loop_limits
    hist = []
    for _ in range(limits.get("rollout", 64)):
        for _ in range(limits.get("denoise", 64)):
            x = denoise_step(x, w)
            if evaluated is not None:
                evaluated(1)
        hist = (hist + [x.numpy()])[-HISTORY:]
        x = to_tensor(x.numpy() * 0.5 + np.mean(hist, axis=0) * 0.5, device)
        if emit is not None:
            emit(x)
    return x.numpy().ravel().tolist()


def toy_request(index: int, loop_limits: Mapping[str, int], dim: int = 8) -> Request:
    rng = np.random.default_rng(1000 + index)
    return Request(
        MODEL_ID,
        {"x": InputPart("vec", rng.standard_normal(dim).astype("float32"))},
        request_id=f"toy-{index}",
        settings=GenerationSettings(loop_limits=dict(loop_limits)),
    )


def toy_spec(dim: int = 8, device: str = "cpu", requires_grad: bool = False) -> ModelSpec:
    return ModelSpec(
        name="toy_rollout",
        model_factory=lambda: ToyRollout(dim, device, requires_grad),
        make_request=lambda i, limits: toy_request(i, limits, dim),
        default_loop_limits={"rollout": 3, "denoise": 3},
        reference=lambda r: handwritten(r, dim, device),
        horizon_loop="rollout",
        budget_loop="denoise",
        device=device,
        work_counts=lambda r: dict(outputs=r.settings.loop_limits['rollout'],
            evals=r.settings.loop_limits['rollout']*r.settings.loop_limits['denoise']),
        reference_with_stream=lambda r, emit, evaluated: handwritten(r, dim, device, emit, evaluated),
        evaluation_nodes=('denoise_step',), output_unit='frames', evaluation_unit='denoiser_rows',
    )
