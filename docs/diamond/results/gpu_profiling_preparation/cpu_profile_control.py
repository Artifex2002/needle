"""CPU-only profiling plumbing and negative controls; not CUDA evidence.

Run with NEEDLE_BACKEND=nd and PYTHONPATH=needle_implementation/python.
Mocks replace CUDA evidence/checkpoint loading solely for a tiny CPU model.
"""

import contextlib
import dataclasses
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import numpy as np
import needle as ndl
from needle.models.diamond import InnerModelConfig

root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(root / "needle_implementation/tools"))
import diamond_gpu_profile as worker  # noqa: E402 (tools path is set above)

out = Path(tempfile.mkdtemp(prefix="needle-profile-cpu-control-"))
cfg = dict(
    inner_model=dataclasses.asdict(
        InnerModelConfig(
            img_channels=1,
            num_steps_conditioning=2,
            cond_channels=8,
            depths=(1,),
            channels=(8,),
            attn_depths=(0,),
            image_size=8,
        )
    ),
    sigma_data=0.5,
    sigma_offset_noise=0.3,
)


def initialize(model, *unused):
    from needle.models.diamond import named_tensors

    rng = np.random.default_rng(441)
    values = {
        name: (rng.normal(size=tensor.shape) * 0.08).astype("float32")
        for name, tensor in named_tensors(model).items()
    }
    np.savez(out / "weights.npz", **values)
    from needle.models.diamond import load_weights

    load_weights(model, out / "weights.npz")


count = 0
with (
    patch.object(worker, "verify_evidence", lambda *a: "CPU_TEST_ONLY"),
    patch.object(worker, "verify_directory", lambda *a: dict(denoiser_config=cfg)),
    patch.object(worker, "load_weights", initialize),
    patch.object(worker, "benchmark_scope", lambda *a: contextlib.nullcontext()),
    patch.object(ndl, "cuda", ndl.cpu),
):
    for mode in ["handwritten", "serial_graph", "fixed_cohort", "continuous"]:
        for phase in ["host", "native"]:
            dest = out / (mode + "-" + phase)
            with patch.object(
                sys,
                "argv",
                [
                    "profile",
                    "--measurement",
                    "/tmp/fake",
                    "--out",
                    str(dest),
                    "--phase",
                    phase,
                    "--mode",
                    mode,
                ],
            ):
                worker.main()
            report = json.loads((dest / "report.json").read_text())
            assert report["passed"] and report["readback_guard"] == "passed"
            if phase == "native":
                assert any(r["api"] == "matmul" for r in report["native_calls"])
            count += 1
    for workload, n in [("mixed_budgets", 8), ("staggered", 4)]:
        for phase in ["host", "native"]:
            dest = out / (workload + "-" + phase)
            with patch.object(
                sys,
                "argv",
                [
                    "profile",
                    "--measurement",
                    "/tmp/fake",
                    "--out",
                    str(dest),
                    "--phase",
                    phase,
                    "--mode",
                    "continuous",
                    "--workload",
                    workload,
                    "--requests",
                    str(n),
                ],
            ):
                worker.main()
            assert json.loads((dest / "report.json").read_text())["passed"]
            count += 1
print(
    json.dumps(
        dict(
            cpu_only_profile_replays=count,
            out=str(out),
            cuda_experiment_performed=False,
        )
    )
)
# Negative controls: the guard must catch captured host readback, and output
# comparison must reject a perturbed replay even when completed-work counts agree.
with (
    patch.object(worker, "verify_evidence", lambda *a: "CPU_TEST_ONLY"),
    patch.object(worker, "verify_directory", lambda *a: dict(denoiser_config=cfg)),
    patch.object(worker, "load_weights", initialize),
    patch.object(worker, "benchmark_scope", lambda *a: contextlib.nullcontext()),
    patch.object(ndl, "cuda", ndl.cpu),
):
    original_factory = worker.FACTORIES["handwritten"]
    for fault in ["host-readback", "changed-output"]:

        def factory(*args):
            ex = original_factory(*args)
            original_run = ex.run
            calls = 0

            def run(workload):
                nonlocal calls
                calls += 1
                if calls == 4 and fault == "host-readback":
                    ndl.Tensor(
                        np.zeros((1,), dtype="float32"), device=ndl.cpu()
                    ).numpy()
                result = original_run(workload)
                if calls == 4 and fault == "changed-output":
                    first = next(iter(result.results.values()))
                    first["final_frame"] = first["final_frame"] + 1
                return result

            ex.run = run
            return ex

        dest = out / fault
        try:
            with (
                patch.dict(worker.FACTORIES, handwritten=factory),
                patch.object(
                    sys,
                    "argv",
                    [
                        "profile",
                        "--measurement",
                        "/tmp/fake",
                        "--out",
                        str(dest),
                        "--phase",
                        "host",
                        "--mode",
                        "handwritten",
                    ],
                ),
            ):
                worker.main()
        except AssertionError as error:
            expected = (
                "host readback"
                if fault == "host-readback"
                else "profiling changed output values"
            )
            assert expected in str(error)
            print("Expected failure verified:", fault)
        else:
            raise AssertionError("negative control was accepted: " + fault)
print(
    json.dumps(
        dict(
            cpu_only_profile_replays=count,
            negative_controls_rejected=2,
            out=str(out),
            cuda_experiment_performed=False,
        )
    )
)
