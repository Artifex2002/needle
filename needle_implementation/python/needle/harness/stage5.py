"""The three Stage 5 generality demos as :class:`ModelSpec`s.

Putting them in the gate means "Stage 5 demos still pass" is checked by the same
validation (batched = isolated = handwritten reference, cancellation, failures,
bounded memory) and can be benchmarked like any other model::

    from needle.harness.stage5 import fusion_spec, decoder_spec, nested_spec
    validate(decoder_spec()).raise_if_failed()

The demos live in ``apps/stage5_demos.py``; importing it registers them.
Each spec's ``reference`` recomputes the demo in NumPy from the same fixed weights,
without the runtime.
"""
import os
import sys
from typing import Mapping

import numpy as np

from needle.runtime import (
    REGISTRY, GenerationSettings, InputPart, ModelConfig, Request,
)

from .spec import ModelSpec

_APPS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "apps"))


def _demos():
    if _APPS not in sys.path:
        sys.path.insert(0, _APPS)
    import stage5_demos  # noqa: registers fusion_demo / decoder_demo / nested_demo

    return stage5_demos


WORDS = ("a", "small", "grey", "cat", "sat", "on", "the", "mat", "dog")
PIXELS, DIM = 16, 4


# ---------------------------------------------------------------- fusion
def _fusion_request(i: int, limits: Mapping[str, int]) -> Request:
    rng = np.random.default_rng(2000 + i)
    text = " ".join(rng.choice(WORDS, size=1 + i % 5))  # 1-5 tokens: exercises padded batching
    return Request("fusion_demo", {
        "image": InputPart("image", rng.integers(0, 256, PIXELS).tolist()),
        "text": InputPart("text", str(text)),
    }, request_id=f"fusion-{i}")


def _fusion_reference(request: Request):
    demos = _demos()
    model = demos.FusionDemo(ModelConfig("fusion_demo"))
    w_img = np.random.default_rng(1).standard_normal((PIXELS, DIM)).astype("float32") * 0.5
    emb = np.random.default_rng(2).standard_normal((32, DIM)).astype("float32") * 0.5
    w_fuse = np.random.default_rng(3).standard_normal((DIM, 3)).astype("float32") * 0.5
    img = np.tanh((np.asarray(request.input("image").payload, dtype="float32") / 255.0) @ w_img)
    txt = emb[model.tokenize(request.input("text").payload)].mean(axis=0)
    return (np.tanh(img + txt) @ w_fuse).tolist()


def fusion_spec(device: str = "cpu") -> ModelSpec:
    _demos()
    return ModelSpec(
        name="fusion_demo",
        model_factory=lambda: REGISTRY.create(ModelConfig("fusion_demo", device=device)),
        make_request=_fusion_request, reference=_fusion_reference, device=device,
        rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------- decoder
def _decoder_request(i: int, limits: Mapping[str, int]) -> Request:
    rng = np.random.default_rng(3000 + i)
    stop_at = float(rng.choice([3.0, 8.0, 40.0, 1e9]))  # some requests stop early on their own
    return Request("decoder_demo", {
        "prompt": InputPart("number", float(rng.uniform(0.5, 2.0))),
        "start": InputPart("number", float(rng.uniform(0.0, 1.0))),
    }, request_id=f"decoder-{i}",
        settings=GenerationSettings(loop_limits=dict(limits), extra={"stop_at": stop_at}))


def _decoder_reference(request: Request):
    prompt = request.input("prompt").payload
    ctx = prompt * np.random.default_rng(4).standard_normal((1, DIM)).astype("float32") * 0.25
    hidden, tok = np.zeros((1, DIM), "float32"), request.input("start").payload
    for _ in range(request.settings.loop_limits.get("decode", 32)):
        hidden = hidden + ctx
        tok = float(tok + hidden.sum())
        if tok >= request.settings.extra["stop_at"]:
            break
    return tok


def decoder_spec(device: str = "cpu") -> ModelSpec:
    _demos()
    return ModelSpec(
        name="decoder_demo",
        model_factory=lambda: REGISTRY.create(ModelConfig("decoder_demo", device=device)),
        make_request=_decoder_request, reference=_decoder_reference,
        default_loop_limits={"decode": 6}, budget_loop="decode", device=device,
        rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------- nested
def _nested_request(i: int, limits: Mapping[str, int]) -> Request:
    rng = np.random.default_rng(4000 + i)
    return Request("nested_demo", {"x": InputPart("number", float(rng.integers(-3, 4)))},
                   request_id=f"nested-{i}", settings=GenerationSettings(loop_limits=dict(limits)))


def _nested_reference(request: Request):
    x = request.input("x").payload
    limits = request.settings.loop_limits
    for _ in range(limits.get("rollout", 16)):
        x = (x + limits.get("refine", 16)) * 2
    return x


def nested_spec(device: str = "cpu") -> ModelSpec:
    _demos()
    return ModelSpec(
        name="nested_demo",
        model_factory=lambda: REGISTRY.create(ModelConfig("nested_demo", device=device)),
        make_request=_nested_request, reference=_nested_reference,
        default_loop_limits={"rollout": 3, "refine": 2}, horizon_loop="rollout",
        budget_loop="refine", device=device, rtol=1e-4, atol=1e-3)


STAGE5_SPECS = {"fusion": fusion_spec, "decoder": decoder_spec, "nested": nested_spec}
