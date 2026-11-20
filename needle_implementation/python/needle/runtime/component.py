"""Component interface: the unit the runtime schedules and batches.

Mirrors M*'s ``NodeSubmodule`` contract (prepare_inputs / can_batch / collate /
forward / split) but is independent of modality and architecture. A component
only ever sees tensors; model-specific meaning lives in the model adapter.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Hashable, List, Mapping, Optional, Sequence

import needle as ndl

from .bundle import TensorBundle
from .device import concat_rows, inference_mode, pad_rows, split_rows, unpad

CONCAT = "concat"  # stack requests along the existing batch axis (default)
PAD = "pad"        # pad axis 1 to the longest request, add "<name>_mask" (rows, max_len)


@dataclass
class ComponentInputs:
    """One request's prepared inputs for a single component step."""

    request_id: str
    bundle: TensorBundle
    rows: int = 1  # batch rows this request contributes to a collated forward
    batch_key: Optional[Hashable] = None  # equal non-None keys may share a forward
    lengths: Dict[str, int] = field(default_factory=dict)  # original lengths of PAD inputs


class Component(ABC):
    """A neural component with a batchable forward pass."""

    #: per-input collation rule; names not listed use ``CONCAT``.
    stacking: Mapping[str, str] = {}
    #: output name -> padded input name: trim that output's axis 1 back to each
    #: request's original length of the input when splitting.
    unpad_outputs: Mapping[str, str] = {}
    #: resource limit on rows per forward (None = unlimited).
    max_batch_rows: Optional[int] = None

    # -- host-side preparation ---------------------------------------------------
    def prepare_inputs(
        self, request_id: str, inputs: TensorBundle, walk: Optional[str] = None
    ) -> Optional[ComponentInputs]:
        """Build one request's inputs for this step. ``None`` declines the row."""
        if not len(inputs):
            raise ValueError(f"{type(self).__name__}: request {request_id} supplied no tensors")
        first = inputs[inputs.names()[0]]
        prepared = ComponentInputs(request_id, inputs, rows=int(first.shape[0]))
        prepared.batch_key = self.batch_key(prepared)
        return prepared

    def batch_key(self, prepared: ComponentInputs) -> Optional[Hashable]:
        """Compatibility key: requests with equal non-None keys may share a forward.

        Default: same tensor names, trailing shapes and dtypes. For inputs with
        the ``PAD`` rule, axis 1 is excluded so different lengths can batch.
        Return ``None`` to opt a request out of batching.
        """
        def trailing(name, t):
            shape = tuple(t.shape[1:])
            return shape[1:] if self.stacking.get(name) == PAD else shape

        return tuple(
            sorted(
                (name, trailing(name, t), str(t.dtype))
                for name, t in prepared.bundle.tensors.items()
            )
        )

    def can_batch(self, group: Sequence[ComponentInputs]) -> bool:
        """May these prepared requests run in one forward?"""
        if not group:
            return False
        if len(group) == 1:
            return True
        key = group[0].batch_key
        if key is None or any(g.batch_key != key for g in group):
            return False
        if self.max_batch_rows is not None and sum(g.rows for g in group) > self.max_batch_rows:
            return False
        return True

    # -- batching ----------------------------------------------------------------
    def collate(self, group: Sequence[ComponentInputs]) -> Dict[str, "ndl.Tensor"]:
        """Merge requests' tensors into one batch. Row order == ``group`` order."""
        names = group[0].bundle.names()
        out = {}
        for name in names:
            rule = self.stacking.get(name, CONCAT)
            tensors = [g.bundle[name] for g in group]
            if rule == CONCAT:
                out[name] = concat_rows(tensors)
            elif rule == PAD:
                out[name], out[f"{name}_mask"], lengths = pad_rows(tensors, axis=1)
                for g, n in zip(group, lengths):
                    g.lengths[name] = n
            else:
                raise NotImplementedError(f"stacking rule '{rule}' for input '{name}'")
        return out

    def forward(
        self, tensors: Mapping[str, "ndl.Tensor"], metas: Sequence[Mapping[str, Any]]
    ) -> Mapping[str, "ndl.Tensor"]:
        """Pure tensors -> tensors on the collated batch. ``metas`` is per request.

        Implement this (stateless) or ``forward_with_state`` (stateful).
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement forward() or forward_with_state()"
        )

    def forward_with_state(
        self,
        tensors: Mapping[str, "ndl.Tensor"],
        metas: Sequence[Mapping[str, Any]],
        states: Sequence[Any],
    ) -> Mapping[str, "ndl.Tensor"]:
        """Forward for components that use runtime-owned state (Stage 3).

        ``states[i]`` is the ``StateHandle`` of the i-th request in the batch:
        read committed values and stage writes/appends through it. Staged writes
        are committed by the engine only if the whole step succeeds. Stateless
        components need not override this.
        """
        return self.forward(tensors, metas)

    def split_outputs(
        self, outputs: Mapping[str, "ndl.Tensor"], group: Sequence[ComponentInputs]
    ) -> List[TensorBundle]:
        """Scatter batched outputs back to requests (same order as ``group``)."""
        sizes = [g.rows for g in group]
        per_name = {name: split_rows(t, sizes) for name, t in outputs.items()}
        bundles = []
        for i, g in enumerate(group):
            tensors = {}
            for name, parts in per_name.items():
                part = parts[i]
                src = self.unpad_outputs.get(name)
                if src is not None:
                    part = unpad(part, g.lengths[src], axis=1)
                tensors[name] = part
            bundles.append(TensorBundle(tensors))
        return bundles

    # -- lifecycle hook ----------------------------------------------------------
    def cleanup_request(self, request_id: str) -> None:
        """Drop any per-request state the component keeps (state ownership is Stage 3)."""

    # -- one-call execution ------------------------------------------------------
    def execute(
        self, group: Sequence[ComponentInputs], states: Optional[Sequence[Any]] = None
    ) -> List[TensorBundle]:
        """prepare'd group -> collate -> one forward -> split. Inference only.

        ``states`` (one ``StateHandle`` per request, same order as ``group``) is
        supplied by the Stage 3 engine; when omitted, plain ``forward`` runs.
        """
        if not self.can_batch(group):
            raise ValueError(
                f"{type(self).__name__}: requests {[g.request_id for g in group]} "
                "are not batch-compatible"
            )
        if states is not None and len(states) != len(group):
            raise ValueError("need exactly one state handle per request in the group")
        with inference_mode():
            collated = self.collate(group)
            metas = [g.bundle.meta for g in group]
            if states is None:
                outputs = self.forward(collated, metas)
            else:
                outputs = self.forward_with_state(collated, metas, list(states))
            total = sum(g.rows for g in group)
            for name, t in outputs.items():
                if t.shape[0] != total:
                    raise ValueError(
                        f"{type(self).__name__}.forward output '{name}' has {t.shape[0]} rows, "
                        f"expected {total}"
                    )
            return self.split_outputs(outputs, group)
