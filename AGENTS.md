# Needle implementation rules

- Implement the model, operators, layers, autograd, graph runtime, scheduling,
  and serving using this repository's own Needle implementation and code written
  from scratch. Do not introduce PyTorch, TensorFlow, JAX, pretrained model
  wrappers, or other libraries' ready-made neural-network abstractions into
  `needle_implementation/python/needle/` or implementation apps.
- Keep the existing Needle backend conventions. NumPy is already a backend and
  may be used for data/array I/O and fixtures; do not use external numerical or
  neural-network routines to bypass operators that need implementing in Needle.
- External ML frameworks are permitted only in clearly separated reference
  validation, fixture/checkpoint export, and benchmark tooling. Export plain
  arrays and metadata so the Needle implementation runs without those frameworks.
- Keep reference environments and dependencies separate from the Needle runtime.
  Do not add reference-only frameworks to runtime dependencies or imports.
- Record pinned upstream revisions, checkpoint/config hashes, inputs, tolerances,
  hardware, commands, and actual test results for correctness/performance claims.

- This development machine is a Mac. Before any CUDA experiments, baseline data
  collection, or GPU benchmarks, tell the user and provide a Colab notebook for
  them to run. Do not assume local CUDA hardware or launch CUDA runs autonomously.
