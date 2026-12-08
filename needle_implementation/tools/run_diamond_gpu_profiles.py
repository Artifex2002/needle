"""Independent optional profiling experiments; never modifies benchmark reports."""

import argparse
import glob
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

from diamond_cuda_check import run_step
from needle.harness.gpu_timing import verify_evidence
from nsight_summary import summarize_sqlite

ROOT = Path(__file__).resolve().parents[2]


def find_nsys(explicit=None):
    if explicit:
        path = shutil.which(str(explicit)) or (
            str(explicit) if Path(explicit).is_file() else None
        )
        if not path:
            raise ValueError("configured nsys executable was not found")
        return path
    path = shutil.which("nsys")
    if path:
        return path
    for pattern in [
        "/opt/nvidia/nsight-systems/*/bin/nsys",
        "/opt/nvidia/nsight-systems-cli/*/bin/nsys",
        "/usr/local/cuda/bin/nsys",
    ]:
        for p in sorted(glob.glob(pattern), reverse=True):
            if os.access(p, os.X_OK):
                return p
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measurement", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--nsys", type=Path)
    args = p.parse_args()
    args.out = args.out.resolve()
    args.measurement = args.measurement.resolve()
    if args.out.exists():
        p.error("--out must be new; preserve earlier profiles")
    evidence = verify_evidence(args.measurement)
    args.out.mkdir(parents=True)
    env = {
        **os.environ,
        "NEEDLE_BACKEND": "nd",
        "PYTHONPATH": str(ROOT / "needle_implementation/python"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    nsys = find_nsys(args.nsys)
    version = (
        run_step("nsys-version", [nsys, "--version"], args.out, env) if nsys else None
    )
    cases = [
        (m, "equal", 4)
        for m in ["handwritten", "serial_graph", "fixed_cohort", "continuous"]
    ]
    cases += [("continuous", "mixed_budgets", 8), ("continuous", "staggered", 4)]
    profiles = []
    for i, (mode, workload, n) in enumerate(cases):
        folder = args.out / f"{i:02d}-{mode}-{workload}"
        folder.mkdir()
        common = [
            sys.executable,
            ROOT / "needle_implementation/tools/diamond_gpu_profile.py",
            "--measurement",
            args.measurement,
            "--mode",
            mode,
            "--workload",
            workload,
            "--requests",
            str(n),
            "--active",
            "4",
            "--batch-cap",
            "4",
        ]
        record = dict(mode=mode, workload=workload, requests=n, stages={})
        for phase in ["host", "native"]:
            result = run_step(
                phase, common + ["--phase", phase, "--out", folder / phase], folder, env
            )
            report = folder / phase / "report.json"
            record["stages"][phase] = dict(
                result,
                passed=result["passed"]
                and report.exists()
                and json.loads(report.read_text()).get("passed", False),
            )
        if not nsys:
            record["nsight"] = dict(
                status="unavailable",
                reason="Nsight Systems CLI not installed/discovered; no kernel/API timeline or idle-gap conclusion available",
            )
        else:
            operations = []
            try:
                prefix = folder.resolve() / "capture"
                command = (
                    [
                        nsys,
                        "profile",
                        "--trace=cuda,osrt",
                        "--sample=none",
                        "--cpuctxsw=none",
                        "--capture-range=cudaProfilerApi",
                        "--capture-range-end=stop",
                        f"--output={prefix}",
                    ]
                    + common
                    + ["--phase", "nsys", "--out", folder / "nsys-worker"]
                )
                capture = run_step("nsys-capture", command, folder, env)
                operations.append(capture)
                rep = prefix.with_suffix(".nsys-rep")
                worker = folder / "nsys-worker/report.json"
                if (
                    not capture["passed"]
                    or not rep.exists()
                    or not worker.exists()
                    or not json.loads(worker.read_text()).get("passed")
                ):
                    raise RuntimeError(
                        "Nsight capture or exact-output worker check failed; inspect raw logs"
                    )
                database = prefix.with_suffix(".sqlite")
                export = (
                    {"passed": True}
                    if database.exists()
                    else run_step(
                        "nsys-export",
                        [nsys, "export", "--type=sqlite", f"--output={database}", rep],
                        folder,
                        env,
                    )
                )
                operations.append(export)
                if not export["passed"] or not database.exists():
                    raise RuntimeError("Nsight SQLite export failed")
                stats = run_step(
                    "nsys-stats",
                    [
                        nsys,
                        "stats",
                        "--report=cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum",
                        "--format=csv",
                        f"--output={folder.resolve() / 'stats'}",
                        database,
                    ],
                    folder,
                    env,
                )
                operations.append(stats)
                reports = [
                    "cuda_gpu_kern_sum",
                    "cuda_api_sum",
                    "cuda_gpu_mem_time_sum",
                    "cuda_gpu_mem_size_sum",
                ]
                csvs = {
                    name: [
                        p.name
                        for p in folder.glob("stats*" + name + "*.csv")
                        if p.stat().st_size
                    ]
                    for name in reports
                }
                stats_ok = stats["passed"] and all(csvs.values())
                activity = summarize_sqlite(database)
                (folder / "activity_span.json").write_text(
                    json.dumps(activity, indent=2) + "\n"
                )
                record["nsight"] = dict(
                    status="complete"
                    if stats_ok and activity["available"]
                    else "partial",
                    stats_passed=stats_ok,
                    stats_csv=csvs,
                    operations=operations,
                    activity_available=activity["available"],
                    report=str(rep.relative_to(args.out)),
                    sqlite=str(database.relative_to(args.out)),
                )
            except Exception:
                record["nsight"] = dict(
                    status="failed", error=traceback.format_exc(), operations=operations
                )
        profiles.append(record)
        (args.out / "progress.json").write_text(json.dumps(profiles, indent=2) + "\n")
    host_ok = all(all(v["passed"] for v in r["stages"].values()) for r in profiles)
    full = host_ok and all(r["nsight"]["status"] == "complete" for r in profiles)
    figures = run_step(
        "profile-figures",
        [
            sys.executable,
            ROOT / "needle_implementation/tools/plot_gpu_profiles.py",
            args.out,
        ],
        args.out,
        env,
    )
    files = {
        str(p.relative_to(args.out)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(args.out.rglob("*"))
        if p.is_file()
    }
    report = dict(
        purpose=__doc__,
        host_native_profiles_passed=host_ok,
        full_profiling_complete=full,
        nsys_executable=nsys,
        nsys_version=version,
        figures=figures,
        measurement_sha256=evidence,
        experiments=profiles,
        files_sha256=files,
        limitations=[
            "all profiler timings are perturbed diagnostics and remain separate from benchmark CSV/plots",
            "kernel/API duration percentages have different denominators; do not add them or call them wall-time utilization",
            "uncovered gaps inside captured activity span do not prove whole-GPU hardware idleness or an exclusively CPU-bound workload",
            "Nsight availability, version-specific reports and host profiling permissions are not guaranteed; unavailable/partial stages are explicit",
        ],
    )
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: report[k]
                for k in [
                    "host_native_profiles_passed",
                    "full_profiling_complete",
                    "nsys_executable",
                ]
            },
            indent=2,
        ),
        flush=True,
    )
    return 0 if full else 1


if __name__ == "__main__":
    raise SystemExit(main())
