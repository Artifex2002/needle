"""Command line: ``python -m needle.harness validate|bench [options]``.

Run from ``needle_implementation/`` with ``PYTHONPATH=python`` (and
``NEEDLE_BACKEND=np`` or ``nd``). The toy model and the three Stage 5 demos are built in; for another
model write a ``ModelSpec`` and call ``validate`` / ``run_benchmark`` directly.
"""
import argparse
import json
import sys
from typing import Optional, Sequence

from .bench import ABLATIONS, EXECUTORS, BenchConfig, BenchmarkMismatch, format_table, run_benchmark, save_report
from .stage5 import STAGE5_SPECS
from .toy import toy_spec
from .validation import ValidationConfig, validate
from .workloads import standard_suite


def _spec(args):
    if args.model == "toy":
        return toy_spec(args.dim, args.device)
    return STAGE5_SPECS[args.model](args.device)


def cmd_validate(args) -> int:
    cfg = ValidationConfig(n_requests=args.n, seed=args.seed, max_active=args.max_active,
                           require_batching=args.require_batching,
                           strict_failure_isolation=args.strict_failure_isolation)
    report = validate(_spec(args), cfg, only=args.only)
    print(report.format())
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report.to_dict(), f, indent=2)
    return 0 if report.passed else 1


def cmd_bench(args) -> int:
    spec = _spec(args)
    executors = list(args.executors) + ([a for a in ABLATIONS if a not in args.executors]
                                        if args.ablations else [])
    cfg = BenchConfig(executors=executors, max_active=args.max_active,
                      max_batch_requests=args.max_batch_requests, warmup=args.warmup,
                      repeats=args.repeats, virtual_idle=not args.real_idle, memory=args.memory,
                      seed=args.seed)
    suite = standard_suite(spec, n=args.n, gap=args.gap, seed=args.seed)
    if args.workloads:
        suite = [w for w in suite if w.name in args.workloads]
    try:
        report = run_benchmark(spec, suite, cfg, progress=lambda m: print("running", m, file=sys.stderr))
    except BenchmarkMismatch as err:
        print(err, file=sys.stderr)
        return 2
    print(format_table(report))
    if args.out:
        print("saved to", save_report(report, args.out))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m needle.harness", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--model", default="toy", choices=["toy", *STAGE5_SPECS],
                        help="toy, or a Stage 5 demo (fusion, decoder, nested)")
        sp.add_argument("--dim", type=int, default=8)
        sp.add_argument("--device", default="cpu", help="cpu or cuda")
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--n", type=int, default=12, help="requests per check / workload")
        sp.add_argument("--max-active", type=int, default=4)

    v = sub.add_parser("validate", help="run the validation checks")
    common(v)
    v.add_argument("--only", nargs="*", default=None)
    v.add_argument("--require-batching", action="store_true")
    v.add_argument("--strict-failure-isolation", action="store_true")
    v.add_argument("--json", default=None)
    v.set_defaults(fn=cmd_validate)

    b = sub.add_parser("bench", help="run the baselines over the standard workloads")
    common(b)
    b.add_argument("--executors", nargs="*", default=list(EXECUTORS), choices=EXECUTORS + ABLATIONS)
    b.add_argument("--ablations", action="store_true",
                   help="also run the Stage 9 ablations (no batching, same-step batching only)")
    b.add_argument("--workloads", nargs="*", default=None)
    b.add_argument("--max-batch-requests", type=int, default=None)
    b.add_argument("--gap", type=float, default=0.002, help="seconds between arrivals")
    b.add_argument("--warmup", type=int, default=2)
    b.add_argument("--repeats", type=int, default=1)
    b.add_argument("--real-idle", action="store_true", help="sleep through idle gaps instead of skipping")
    b.add_argument("--memory", action="store_true", help="extra tracemalloc pass for peak memory")
    b.add_argument("--out", default=None, help="directory for results.json / summary.csv")
    b.set_defaults(fn=cmd_bench)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
