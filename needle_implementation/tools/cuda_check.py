"""Compatibility entrypoint for correctness-only CUDA validation.

Use --reference-python <isolated reference venv>/bin/python --out <new directory>.
See docs/diamond/cuda_correctness.md and the user-run Colab notebook.
"""
from diamond_cuda_check import main

if __name__ == '__main__':
    raise SystemExit(main())
