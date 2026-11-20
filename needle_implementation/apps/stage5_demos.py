"""Stage 5 generality demonstrations.

Each model is added purely through declarations and adapters (a graph, state
specs, components, input/output hooks) and registered by name. None of them
needs changes to the engine, interpreter or scheduler. The computations are
tiny but use real Needle ops.

    fusion_demo    image tensor + token ids -> two encoders -> fusion
                   (multiple inputs, parallel branches, a join, padded tokens)
    decoder_demo   encode once -> stateful iterative decoder with early stop
                   (Walk transitions, retained state, stopping, streamed tokens)
    nested_demo    outer rollout loop containing an inner refinement loop
                   (nested control flow, independent per-request limits)

Configs live in configs/*.yaml. Run all three with:
    PYTHONPATH=python:apps python apps/stage5_demos.py
"""
import zlib

import numpy as np

import needle as ndl
from needle import init, ops
from needle.runtime import (
    Component, Graph, GraphNode, Loop, Model, Parallel, Sequential, TensorBundle,
    Walk, WalkStep, register_model, to_tensor,
)
from needle.runtime.component import PAD
from needle.runtime.model import StateSpec

DIM = 4


def _fixed(shape, seed, device, scale=0.5):
    rng = np.random.default_rng(seed)
    return to_tensor((rng.standard_normal(shape) * scale).astype("float32"), device)


# ---------------------------------------------------------------- 1. fusion
class ImageEncoder(Component):
    def __init__(self, pixels, device):
        self.w = _fixed((pixels, DIM), 1, device)

    def forward(self, t, metas):
        return {"h": ops.tanh(t["x"] @ self.w)}


class TextEncoder(Component):
    """Masked mean of token embeddings; token lists of any length batch together."""

    stacking = {"tokens": PAD}

    def __init__(self, vocab, device):
        self.vocab = vocab
        self.emb = _fixed((vocab, DIM), 2, device)

    def forward(self, t, metas):
        tokens, mask = t["tokens"], t["tokens_mask"]
        b, length = tokens.shape
        onehot = init.one_hot(self.vocab, tokens.reshape((b * length,)),
                              device=tokens.device, dtype=tokens.dtype)
        vecs = (onehot @ self.emb).reshape((b, length, DIM))
        vecs = vecs * mask.reshape((b, length, 1)).broadcast_to((b, length, DIM))
        count = mask.sum(axes=(1,)).reshape((b, 1)).broadcast_to((b, DIM))
        return {"h": vecs.sum(axes=(1,)) / count}


class Fuse(Component):
    def __init__(self, device):
        self.w = _fixed((DIM, 3), 3, device)

    def forward(self, t, metas):
        return {"y": ops.tanh(t["a"] + t["b"]) @ self.w}


@register_model("fusion_demo", description="image + text -> two encoders -> fusion")
class FusionDemo(Model):
    PIXELS = 16
    VOCAB = 32

    @property
    def nodes(self):
        return ("image_encoder", "text_encoder", "fuse")

    def declare_graph(self):
        body = Parallel([
            GraphNode("image_encoder", {"x": "image"}, {"h": "img_feat"}),
            GraphNode("text_encoder", {"tokens": "tokens"}, {"h": "txt_feat"}),
            GraphNode("fuse", {"a": "img_feat", "b": "txt_feat"}, {"y": "fused"}),
        ])
        return Graph([Walk("fuse", body, {"logits": "fused"})])

    def create_component(self, node, device, dtype):
        return {
            "image_encoder": lambda: ImageEncoder(self.PIXELS, device),
            "text_encoder": lambda: TextEncoder(self.VOCAB, device),
            "fuse": lambda: Fuse(device),
        }[node]()

    def tokenize(self, text):
        return [zlib.crc32(w.encode()) % self.VOCAB for w in text.lower().split()]

    def process_input(self, request):
        img = np.asarray(request.input("image").payload, dtype="float32").reshape(1, -1)
        if img.shape[1] != self.PIXELS:
            raise ValueError(f"image must have {self.PIXELS} pixels, got {img.shape[1]}")
        ids = self.tokenize(request.input("text").payload)
        if not ids:
            raise ValueError("text must contain at least one token")
        dev = self.config.device
        return TensorBundle({
            "image": to_tensor(img / 255.0, dev),
            "tokens": to_tensor(np.asarray([ids], dtype="float32"), dev),
        })

    def select_walks(self, request):
        return [WalkStep("fuse")]

    def postprocess(self, request, outputs):
        return outputs["logits"].numpy().ravel().tolist()


# --------------------------------------------------------------- 2. decoder
class Encoder(Component):
    def __init__(self, device):
        self.w = _fixed((1, DIM), 4, device, scale=0.25)

    def forward(self, t, metas):
        b = t["x"].shape[0]
        return {"h": t["x"] @ self.w}


class Decoder(Component):
    """hidden <- hidden + context;  next = tok + sum(hidden).  Stops past `stop_at`.

    ``hidden`` is runtime-owned per-request state; ``history`` is a bounded
    history of emitted tokens. The stop signal is per row, via output meta.
    """

    def __init__(self):
        self._stops = []

    def forward_with_state(self, t, metas, states):
        tok, ctx = t["tok"].numpy(), t["context"].numpy()
        nxt, self._stops = [], []
        for i, (h, meta) in enumerate(zip(states, metas)):
            hidden = h.read("hidden").numpy() + ctx[i:i + 1]
            h.write("hidden", to_tensor(hidden))
            value = tok[i:i + 1] + hidden.sum(axis=1, keepdims=True)
            h.append("history", to_tensor(value))
            nxt.append(value)
            self._stops.append(float(value[0, 0]) >= meta["stop_at"])
        return {"next": to_tensor(np.concatenate(nxt, axis=0), t["tok"].device)}

    def split_outputs(self, outputs, group):
        bundles = super().split_outputs(outputs, group)
        return [TensorBundle(b.tensors, {"stop_loops": ("decode",)} if stop else {})
                for b, stop in zip(bundles, self._stops)]


@register_model("decoder_demo", description="encode -> stateful iterative decoder")
class DecoderDemo(Model):
    @property
    def nodes(self):
        return ("encoder", "decoder")

    def declare_graph(self):
        encode = Walk("encode", GraphNode("encoder", {"x": "prompt"}, {"h": "context"}),
                      {"context": "context"})
        decode = Walk("decode", Loop(
            "decode", GraphNode("decoder", {"tok": "tok", "context": "context"}, {"next": "next"}),
            64, carry={"next": "tok"}, outputs={"last": "next"},
        ), {"last": "last"})
        return Graph([encode, decode])

    def declare_state(self):
        return [
            StateSpec("hidden", owner="decoder", shape=(1, DIM)),
            StateSpec("history", owner="decoder", shape=(1, 1), capacity=8),
        ]

    def create_component(self, node, device, dtype):
        return Encoder(device) if node == "encoder" else Decoder()

    def process_input(self, request):
        dev = self.config.device
        return TensorBundle(
            {"prompt": to_tensor([[float(request.input("prompt").payload)]], dev),
             "tok": to_tensor([[float(request.input("start").payload)]], dev)},
            {"stop_at": float(request.settings.extra.get("stop_at", 1e9))},
        )

    def select_walks(self, request):
        return [WalkStep("encode"), WalkStep("decode", bind={"context": "context"})]

    def stream(self, request, node, outputs):
        if node == "decoder":
            return outputs["next"].numpy().item()  # one emitted token per step
        return None

    def postprocess(self, request, outputs):
        return outputs["last"].numpy().item()


# ---------------------------------------------------------------- 3. nested
class Add(Component):
    def forward(self, t, metas):
        return {"next": t["x"] + 1}


class Scale(Component):
    def forward(self, t, metas):
        return {"frame": t["x"] * 2}


@register_model("nested_demo", description="rollout loop containing refinement loop")
class NestedDemo(Model):
    @property
    def nodes(self):
        return ("refine_step", "scale")

    def declare_graph(self):
        refine = Loop("refine", GraphNode("refine_step", ["x"], ["next"]), 16,
                      carry={"next": "x"}, outputs={"refined": "next"})
        rollout = Loop("rollout", Sequential([
            refine, GraphNode("scale", {"x": "refined"}, {"frame": "frame"}),
        ]), 16, carry={"frame": "x"}, outputs={"final": "frame"})
        return Graph([Walk("rollout", rollout, {"final": "final"})])

    def create_component(self, node, device, dtype):
        return Add() if node == "refine_step" else Scale()

    def process_input(self, request):
        return TensorBundle({"x": to_tensor([[float(request.input("x").payload)]], self.config.device)})

    def select_walks(self, request):
        return [WalkStep("rollout")]

    def stream(self, request, node, outputs):
        return outputs["frame"].numpy().item() if node == "scale" else None

    def postprocess(self, request, outputs):
        return outputs["final"].numpy().item()


# ------------------------------------------------------------------ demo run
if __name__ == "__main__":
    import os
    from needle.runtime import InputPart, Server

    here = os.path.join(os.path.dirname(__file__), "..", "configs")
    img = (np.arange(16) * 16).tolist()

    with Server(os.path.join(here, "fusion_demo.yaml")).running() as s:
        ids = [s.submit({"image": InputPart("image", img), "text": InputPart("text", t)})
               for t in ("a cat", "a small grey cat on a mat")]
        print("fusion:", [[round(v, 4) for v in s.result(i, timeout=10)] for i in ids])

    with Server(os.path.join(here, "decoder_demo.yaml")).running() as s:
        rid = s.submit({"prompt": InputPart("number", 2.0), "start": InputPart("number", 0.0)},
                       extra={"stop_at": 10.0})
        out = s.result(rid, timeout=10)
        print("decoder:", out)

    with Server(os.path.join(here, "nested_demo.yaml")).running() as s:
        a = s.submit({"x": InputPart("number", 1.0)}, loop_limits={"rollout": 2, "refine": 3})
        b = s.submit({"x": InputPart("number", 0.0)}, loop_limits={"rollout": 3, "refine": 1})
        print("nested:", s.result(a, timeout=10), s.result(b, timeout=10))
