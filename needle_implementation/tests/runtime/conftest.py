import os

# The runtime is backend-agnostic; default to numpy so these tests need no compiled backend.
os.environ.setdefault("NEEDLE_BACKEND", "np")
