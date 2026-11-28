"""One-command CUDA validation for a Colab GPU runtime (nobody has run CUDA yet).

    !cd needle_implementation && python tools/cuda_check.py            # build + everything
    !cd needle_implementation && python tools/cuda_check.py --skip-build

Steps (each is recorded, a failing step does not stop the later ones):
  0. deps        PyYAML, pybind11 and mugrade importable (--install-deps pip-installs what is missing)
  1. gpu         nvidia-smi
  2. build       `make` (cmake; builds the CPU and CUDA backends)
  3. smoke       import needle with NEEDLE_BACKEND=nd, run matmul/conv-ish ops on cuda() vs NumPy
  4. hw3 / hw4   pytest tests/hw3 tests/hw4 with NEEDLE_BACKEND=nd (the CUDA params run when a GPU exists)
  5. runtime     pytest tests/runtime with NEEDLE_BACKEND=nd
  6. harness     pytest tests/harness with NEEDLE_BACKEND=nd
  7. validate    python -m needle.harness validate --device cuda
  8. bench       python -m needle.harness bench --device cuda  (saved under cuda_check_out/bench)

Writes cuda_check_out/cuda_check.json and exits non-zero if any step failed.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "cuda_check_out")

SMOKE = r"""
import numpy as np, needle as ndl
dev = ndl.cuda()
assert dev.enabled(), "ndl.cuda() reports the CUDA backend is not enabled"
rng = np.random.default_rng(0)
a, b = rng.standard_normal((37, 53)).astype('float32'), rng.standard_normal((53, 29)).astype('float32')
got = (ndl.Tensor(a, device=dev) @ ndl.Tensor(b, device=dev)).numpy()
np.testing.assert_allclose(got, a @ b, rtol=1e-4, atol=1e-4)
x = ndl.Tensor(a, device=dev)
np.testing.assert_allclose(ndl.ops.tanh(x).numpy(), np.tanh(a), rtol=1e-4, atol=1e-5)
np.testing.assert_allclose(x.sum(axes=(1,)).numpy(), a.sum(1), rtol=1e-4, atol=1e-4)
print("cuda smoke ok")
"""


def run(name, cmd, env_extra=None, timeout=3600):
    env = {**os.environ, **(env_extra or {})}
    start = time.time()
    try:
        p = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True, timeout=timeout)
        code, out = p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        code, out = -1, f"timed out after {timeout}s"
    except FileNotFoundError as err:
        code, out = 127, str(err)
    tail = "\n".join(out.strip().splitlines()[-12:])
    print(f"[{'ok' if code == 0 else 'FAIL'}] {name} ({time.time() - start:.0f}s)")
    if code != 0:
        print("    " + tail.replace("\n", "\n    "))
    return {"step": name, "cmd": " ".join(cmd), "returncode": code,
            "seconds": round(time.time() - start, 1), "tail": tail}


DEPS = {  # import name -> pip requirement
    "yaml": "pyyaml",
    "pybind11": "pybind11",
    "mugrade": "git+https://github.com/dlsyscourse/mugrade.git",  # course grader used by tests/hw3, hw4
}


def check_deps(install: bool):
    missing = []
    for mod, req in DEPS.items():
        if subprocess.run([sys.executable, "-c", f"import {mod}"], capture_output=True).returncode != 0:
            missing.append(req)
    if missing and install:
        run("install_deps", [sys.executable, "-m", "pip", "install", "-q", *missing])
        missing = [r for m, r in DEPS.items() if subprocess.run(
            [sys.executable, "-c", f"import {m}"], capture_output=True).returncode != 0]
    step = {"step": "deps", "cmd": "import " + ", ".join(DEPS), "returncode": 1 if missing else 0,
            "seconds": 0.0, "tail": ("missing: " + " ".join(missing) + "\n  pip install " + " ".join(missing))
            if missing else "all present"}
    print(f"[{'FAIL' if missing else 'ok'}] deps" + (f"  -> pip install {' '.join(missing)}" if missing else ""))
    return step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--install-deps", action="store_true", help="pip install missing dependencies")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--n", type=int, default=16, help="requests per benchmark workload")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    nd = {"NEEDLE_BACKEND": "nd", "PYTHONPATH": os.path.join(HERE, "python")}
    py = sys.executable
    steps = [check_deps(args.install_deps), run("gpu", ["nvidia-smi"])]
    if not args.skip_build:
        steps.append(run("build", ["make"]))
    steps += [
        run("smoke", [py, "-c", SMOKE], nd),
        run("hw3_hw4_tests", [py, "-m", "pytest", "tests/hw3", "tests/hw4", "-q", "-x", "--no-header"], nd),
        run("runtime_tests", [py, "-m", "pytest", "tests/runtime", "-q", "--no-header"], nd),
        run("harness_tests", [py, "-m", "pytest", "tests/harness", "-q", "--no-header"], nd),
        run("validate_cuda", [py, "-m", "needle.harness", "validate", "--device", "cuda",
                              "--json", os.path.join(OUT, "validate_cuda.json")], nd),
        run("bench_cuda", [py, "-m", "needle.harness", "bench", "--device", "cuda", "--n", str(args.n),
                           "--out", os.path.join(OUT, "bench")], nd),
    ]
    with open(os.path.join(OUT, "cuda_check.json"), "w") as f:
        json.dump(steps, f, indent=2)
    bad = [s["step"] for s in steps if s["returncode"] != 0]
    print("\nALL STEPS PASSED" if not bad else f"\nFAILED STEPS: {bad}")
    print("details:", os.path.join(OUT, "cuda_check.json"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
