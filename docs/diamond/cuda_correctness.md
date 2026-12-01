# Step 3: user-run CUDA correctness

**Status: functional CUDA correctness validated on the user's T4; see the
[review and retained original failure](cuda_t4_review.md).** The original aggregate
failed only because a CPU benchmark test was incorrectly selected. The runner
scope is fixed locally; a corrected aggregate GPU rerun remains outstanding and
can be combined with the next GPU campaign. No CUDA work ran on this Mac.

Open `notebooks/diamond_cuda_correctness.ipynb` in Colab, select a GPU runtime
(T4 is a suitable first target), and run its cells in order. The notebook pins a
Needle code commit and the existing original-DIAMOND/checkpoint revisions.
[Colab GPU availability varies](https://research.google.com/colaboratory/faq.html);
this campaign requires an allocated NVIDIA GPU and `nvcc` and fails explicitly
when either is absent. Use Colab's local `/content` disk; no Drive mount or
credentials are needed. Setup/network failures are retained as logs too.

The notebook downloads a ZIP with summary JSON, full logs, pytest XML, raw
Needle/reference arrays, their manifests and provenance. Send that ZIP back for
review, including on failure. If setup fails before the campaign, run the final
packaging/download cell manually to retain setup diagnostics. Restarting the
runtime removes its local files, so download evidence first.

## Environments and execution

An isolated bootstrap uses `venv --without-pip`, the
[official get-pip installer](https://pip.pypa.io/en/stable/installation/), and
`pip==25.3`, then installs `uv==0.9.7`. The installer source/hash are retained
in setup evidence; no system ensurepip package is required. Using its
[managed-Python support](https://docs.astral.sh/uv/guides/install-python/), the
notebook creates two separate Python 3.11.11 environments. Runtime/test packages
are pinned in `needle_implementation/tools/colab/requirements.needle.txt`;
reference-only packages are pinned separately in `requirements.reference.txt`.
The latter additionally installs CPU-only torch 2.4.1 from its official wheel
index. Resolved packages are saved. No torch/TensorFlow/JAX package is installed
or importable in the Needle environment; no external ML framework enters model,
operators or runtime execution.

CMake now uses the explicitly selected Python executable for interpreter,
module-development headers and pybind11 discovery, rather than mixing it with
system `python3`/`python3-config`.
[FindPython's module-development component](https://cmake.org/cmake/help/latest/module/FindPython.html)
supports this separation. CMake 3.26.4 is pinned in the notebook for the existing
FindCUDA build; the CUDA kernel source is unchanged in this preparation.

The separate reference process runs **on CPU**, with CUDA hidden, to export the
pinned checkpoint and float32/float64 oracles on the exact states Needle generated
on CUDA. This is an implementation-correctness comparison, not a framework GPU
performance baseline. GPU framework baselines belong to step 5.

## Required gates

| Gate | Required evidence |
| --- | --- |
| Hardware/build | nvidia-smi, nvcc, compiler/CMake versions, full configure/build logs, source revision and compiled-extension SHA256 |
| GPU execution/framework isolation | An actual CUDA allocation/kernel/readback succeeds; no external ML framework is importable in the Needle environment |
| Kernels and Diamond fixture paths | CUDA-specific layout/setitem/reduction/elementwise/matmul tests plus normalization, image, Fourier/concat, attention/conv, model loading, sampler and runtime fixture tests explicitly select CUDA |
| State ownership | State snapshot/history/shared-copy tests explicitly exercise CUDA; CPU-only generic lifecycle regressions also remain in that test module |
| Real-checkpoint numerical acceptance | Four cases, eight frames each, 96 calls; identical-input CPU float32/float64 replay, unchanged numerical policy, strict failures retained separately |
| Real runtime parity | Two real eight-frame requests: standalone CUDA trace vs serial and batched CUDA graph outputs exactly; 16 frames, 48 scheduled row evaluations and an actual batch of two; host readback forbidden inside execution |
| Lifecycle/isolation | Real-checkpoint validation harness on CUDA: mixed budgets, row reordering, arrivals/refill, cancellation/failure cleanup, streams, autograd-history and repeated-wave checks |

`NEEDLE_TEST_DEVICE=cuda` is explicit and errors when the backend is unavailable.
Ordinary test runs keep their previous CPU device selection. The campaign checks
pytest XML for executed CUDA parameter cases and CUDA-specific kernel cases;
zero executed GPU tests cannot pass. Existing NumPy-float64-only tests can skip
and are shown in the XML. Framework-free plain-array fixture checks replace the
old helper's requirement for course grader/PyTorch test dependencies.

The runner continues independent diagnostic stages after a test failure and
blocks stages whose inputs could not be generated. Missing stages, crashes,
failed tests, failed numerical gates or missing GPU execution make `passed=false`.
CPU benchmark accounting tests have an explicit `cpu_benchmark` marker and are
excluded from this correctness-only runner; their ordinary CPU coverage and the
CUDA timing rejection guard remain intact.
A failure remains evidence to investigate; the notebook does not widen tolerances,
substitute reference pixels or change compiler math flags to force a pass.

## CLI and scope

After creating the two environments and exporting the pinned checkpoint arrays:

```bash
# Run on the user's GPU machine, from the repository root.
PATH=/path/to/needle-env/bin:$PATH /path/to/needle-env/bin/python \
  needle_implementation/tools/diamond_cuda_check.py \
  --reference-python /path/to/reference-env/bin/python --out /tmp/new-cuda-attempt
```

The legacy `tools/cuda_check.py` now delegates to this correctness-only CLI; its
old implicit benchmark and automatic course-dependency installation are removed.
Use a fresh output directory per attempt, including when retrying a failed build.

The existing [numerical policy](numerical_acceptance.md) remains unchanged.
Strict quantized/free-rollout differences are diagnostics, and tolerance acceptance
does not establish bitwise equality or long-horizon quality. The memory lifecycle
check counts objects/state, not native GPU bytes. Timings in logs are diagnostic
only. Step 4 still needs valid native synchronization/timing and memory counters;
step 5 still needs representative workloads, latency/throughput objectives and
same-hardware baseline comparisons. No reward/end predictor, policy, distributed
runtime, CUDA graph capture or serving performance is established by this notebook.

## Local preparation checks

On the Mac CPU, the final combined suites pass **341 tests/13 skips** with the
NumPy backend and **412 tests/19 skips** with NDArray. Twelve new CUDA-only cases
skip deliberately in both local runs; they must execute in Colab. Four new CPU
orchestration tests check explicit device selection, skipped-GPU detection,
failed-test XML accounting and preservation of failed subprocess logs. Notebook
JSON/schema and every Python cell are validated without executing GPU cells.
The selected-Python CMake change configured, compiled and imported a temporary
CPU extension successfully (local Python 3.13.9/CMake 4.2.3); this does not validate
the pinned Linux/CUDA build. The existing 96-call CPU numerical report still
passes after adding explicit device selection.

An earlier full native run during setup hit the known elapsed-time-sensitive
`test_real_idle_waits_for_arrivals` failure (idle 0.01835s below 0.02s; wall
0.05781s above 0.04s). The final full run passed in 7.31s after competing work
ended; no assertion was changed. The final NumPy run passed in 5.57s.
