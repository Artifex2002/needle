"""Device-weight loading, kept separate from model configuration.

``ModelConfig`` only describes a deployment. A ``ComponentStore`` materializes
it: each node's component (and therefore its weights) is built once and shared
by every request that uses the model.
"""
import threading
from collections import Counter
from typing import Dict

from .component import Component
from .device import freeze, resolve_device, resolve_dtype
from .model import Model


class ComponentStore:
    def __init__(self, model: Model):
        self.model = model
        self.device = resolve_device(model.config.device)
        self.dtype = resolve_dtype(model.config.dtype)
        self._components: Dict[str, Component] = {}
        self._lock = threading.Lock()
        self.build_counts: Counter = Counter()

    def get(self, node: str) -> Component:
        if node not in self.model.nodes:
            raise KeyError(f"model '{self.model.model_id}' has no node '{node}'")
        comp = self._components.get(node)
        if comp is None:
            with self._lock:
                comp = self._components.get(node)
                if comp is None:
                    comp = self.model.create_component(node, self.device, self.dtype)
                    module = getattr(comp, "module", None)
                    if module is not None and hasattr(module, "parameters"):
                        freeze(module)
                    limit = self.model.config.batch_limits.get(node)
                    if limit is not None:
                        comp.max_batch_rows = limit
                    self._components[node] = comp
                    self.build_counts[node] += 1
        return comp

    def loaded_nodes(self):
        return tuple(self._components)

    def release(self) -> None:
        with self._lock:
            self._components.clear()
