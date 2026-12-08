"""Separate diagnostic replay: host cProfile, native-call shapes, or Nsight range."""

import argparse
from contextlib import ExitStack
import cProfile
import csv
import gc
import hashlib
import json
from pathlib import Path
import pstats
import time
from unittest.mock import patch

import numpy as np
import needle as ndl
from needle import measurement
from needle.backend_selection import array_api
from needle.harness.bench import BenchConfig, FACTORIES
from needle.harness.gpu_timing import benchmark_scope, verify_evidence
from needle.models.diamond import (
    Denoiser,
    DenoiserConfig,
    InnerModelConfig,
    load_weights,
)
from diamond_gpu_benchmark import workload
from reference.fixture_io import verify_directory

ROOT = Path(__file__).resolve().parents[2]


def fingerprints(results):
    def encode(value):
        if isinstance(value, dict):
            return b"".join(
                str(k).encode() + encode(v) for k, v in sorted(value.items())
            )
        if isinstance(value, (tuple, list)):
            return b"".join(encode(v) for v in value)
        array = value.numpy() if isinstance(value, ndl.Tensor) else np.asarray(value)
        if not np.isfinite(array).all():
            raise ValueError("nonfinite profile result")
        return str(array.shape).encode() + str(array.dtype).encode() + array.tobytes()

    return {
        rid: hashlib.sha256(encode(value)).hexdigest() for rid, value in results.items()
    }


def shape_key(name, args):
    if name == "matmul":
        return json.dumps(
            dict(m=int(args[3]), n=int(args[4]), p=int(args[5])), sort_keys=True
        )
    if name in ("compact", "ewise_setitem"):
        return json.dumps(
            dict(shape=list(args[2]), strides=list(args[3]), offset=int(args[4])),
            sort_keys=True,
        )
    return "all"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measurement", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--phase", choices=["host", "native", "nsys"], required=True)
    p.add_argument(
        "--mode",
        choices=["handwritten", "serial_graph", "fixed_cohort", "continuous"],
        required=True,
    )
    p.add_argument(
        "--workload", choices=["equal", "mixed_budgets", "staggered"], default="equal"
    )
    p.add_argument("--requests", type=int, default=4)
    p.add_argument("--active", type=int, default=4)
    p.add_argument("--batch-cap", type=int, default=4)
    args = p.parse_args()
    if args.out.exists():
        p.error("--out must be new")
    if min(args.requests, args.active, args.batch_cap) < 1:
        p.error("positive counts required")
    evidence = verify_evidence(args.measurement)
    args.out.mkdir(parents=True)
    device = ndl.cuda()
    fixture = verify_directory(ROOT / "docs/diamond/fixtures")
    cfg = fixture["denoiser_config"]
    model = Denoiser(
        DenoiserConfig(
            InnerModelConfig(**cfg["inner_model"]),
            cfg["sigma_data"],
            cfg["sigma_offset_noise"],
        ),
        device,
    )
    cache = ROOT / ".reference/diamond/fixtures"
    load_weights(model, cache / "weights.needle.npz", cache / "manifest.json")
    from needle.harness.diamond import diamond_spec

    spec = diamond_spec(
        model, max_frames=2, max_denoise_steps=3, default_frames=2, seed=2026
    )
    wl = workload(spec, args.workload, args.requests, 2, 0.2)
    config = BenchConfig(
        max_active=args.active,
        max_batch_requests=args.batch_cap,
        virtual_idle=False,
        warmup=0,
        cuda_measurement_report=str(args.measurement),
    )
    native = {}
    profiler = cProfile.Profile()

    def wrapped(name, original):
        def call(*values, **kwargs):
            key = (name, shape_key(name, values))
            start = time.perf_counter()
            result = original(*values, **kwargs)
            elapsed = time.perf_counter() - start
            rec = native.setdefault(key, dict(calls=0, host_wall_s=0.0))
            rec["calls"] += 1
            rec["host_wall_s"] += elapsed
            return result

        return call

    def forbidden(*unused):
        raise AssertionError("host readback inside captured profiling range")

    with benchmark_scope(spec.device, args.measurement):
        ex = FACTORIES[args.mode](spec, config)
        ex.prepare()
        from needle.harness import bench, gpu_timing

        def unobserved_run():
            with (
                patch.object(bench, "digest", lambda value: None),
                patch.object(gpu_timing, "CompletionTimeline", lambda *a, **k: None),
            ):
                return ex.run(wl)

        warm = unobserved_run()
        expected = fingerprints(warm.results)
        warm.results.clear()
        ex.results.clear()
        del warm
        gc.collect()
        measurement.synchronize(device)
        reference = []
        for _ in range(2):
            result = unobserved_run()
            assert fingerprints(result.results) == expected
            reference.append(result.wall)
            result.results.clear()
            ex.results.clear()
            del result
        gc.collect()
        measurement.synchronize(device)
        with ExitStack() as stack:
            # The harness's ordinary post-timing digests would otherwise add
            # D2H copies to the profiler range. Exact hashes are checked below.
            stack.enter_context(patch.object(bench, "digest", lambda value: None))
            stack.enter_context(
                patch.object(gpu_timing, "CompletionTimeline", lambda *a, **k: None)
            )
            stack.enter_context(patch.object(ndl.Tensor, "numpy", forbidden))
            stack.enter_context(patch.object(array_api.NDArray, "numpy", forbidden))
            if args.phase == "native":
                for name in dir(device.mod):
                    if name in (
                        "Array",
                        "matmul",
                        "compact",
                        "fill",
                        "from_numpy",
                        "to_numpy",
                        "ewise_setitem",
                        "scalar_setitem",
                    ) or name.startswith(("ewise_", "scalar_", "reduce_")):
                        original = getattr(device.mod, name)
                        if callable(original):
                            stack.enter_context(
                                patch.object(device.mod, name, wrapped(name, original))
                            )
            if args.phase == "host":
                profiler.enable()
            if args.phase == "nsys":
                device.profiler_start()
            try:
                result = ex.run(wl)
            finally:
                if args.phase == "nsys":
                    device.profiler_stop()
                if args.phase == "host":
                    profiler.disable()
        actual = fingerprints(result.results)
        assert actual == expected, "profiling changed output values"
        assert (
            result.outputs == result.expected_outputs
            and result.evals == result.expected_evals
        )
        if (
            args.mode == "continuous"
            and args.workload == "equal"
            and args.batch_cap > 1
        ):
            assert result.max_batch > 1, (
                "batch profiling case did not exercise batching"
            )
    if args.phase == "host":
        profiler.dump_stats(str(args.out / "host.pstats"))
        with (args.out / "host.cumulative.txt").open("w") as stream:
            pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats(
                "cumulative"
            ).print_stats(150)
        stats = pstats.Stats(profiler)
        with (args.out / "host.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "file",
                    "line",
                    "function",
                    "primitive_calls",
                    "total_calls",
                    "self_wall_s",
                    "cumulative_wall_s",
                ]
            )
            for (file, line, fn), value in sorted(
                stats.stats.items(), key=lambda item: item[1][3], reverse=True
            ):
                writer.writerow([file, line, fn, *value[:4]])
    native_rows = [
        dict(api=name, shape=shape, **v)
        for (name, shape), v in sorted(
            native.items(), key=lambda item: item[1]["host_wall_s"], reverse=True
        )
    ]
    if args.phase == "native":
        with (args.out / "native_calls.csv").open("w") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=["api", "shape", "calls", "host_wall_s"]
            )
            writer.writeheader()
            writer.writerows(native_rows)
    (args.out / "scheduler-trace.json").write_text(
        json.dumps(result.traces, indent=2) + "\n"
    )
    report = dict(
        passed=True,
        purpose=__doc__,
        phase=args.phase,
        mode=args.mode,
        workload=args.workload,
        requests=len(wl.arrivals),
        frames=result.outputs,
        denoiser_rows=result.evals,
        maximum_batch=result.max_batch,
        warmup_excluded=True,
        unprofiled_completed_wall_s=reference,
        profiled_completed_wall_s=result.wall,
        exact_output_sha256=actual,
        measurement_sha256=evidence,
        readback_guard="passed",
        native_calls=native_rows,
        limitations=[
            "instrumented diagnostics, never a benchmark replacement",
            "cProfile/native-call wall time includes waits and profiler overhead; it is not pure CPU execution or GPU kernel time",
            "capture excludes loading/warmup, completion-event observers and output copies; workload-boundary native fences remain",
            "native-call profiling is a separate replay from Nsight; correlate families/shapes as hypotheses, not exact cross-run call IDs",
        ],
    )
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: report[k]
                for k in ["passed", "phase", "mode", "frames", "denoiser_rows"]
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
