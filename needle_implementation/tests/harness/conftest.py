import os

# Like tests/runtime: default to the NumPy backend so no compiled backend is needed.
os.environ.setdefault("NEEDLE_BACKEND", "np")
