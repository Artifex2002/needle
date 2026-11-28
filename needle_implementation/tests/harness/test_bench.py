"""Benchmark harness: workloads, baselines, metrics, agreement gate, saved output."""
import json
import os

import pytest

from needle.harness import toy_spec
from needle.harness.bench import (
    EXECUTORS, BenchConfig, BenchmarkMismatch, Clock, format_table, run_benchmark, save_report,
)
from needle.harness.workloads import (
    bursts, equal, mixed_budgets, mixed_horizons, staggered, standard_suite, warmup_workload,
)

SPEC = toy_spec()


# ----------------------------------------------------------------- workloads
def test_workload_shapes():
    w = equal(SPEC, 5)
    assert len(w) == 5 and {a.time for a in w.arrivals} == {0.0}
    s = staggered(SPEC, 4, gap=0.5)
    assert [a.time for a in s.arrivals] == [0.0, 0.5, 1.0, 1.5]
    b = bursts(SPEC, n_bursts=3, burst_size=2, gap=1.0)
    assert [a.time for a in b.arrivals] == [0, 0, 1, 1, 2, 2]
    h = mixed_horizons(SPEC, 30, [1, 2, 6], seed=3)
    assert {a.loop_limits["rollout"] for a in h.arrivals} == {1, 2, 6}
    d = mixed_budgets(SPEC, 30, [1, 4], seed=3)
    assert {a.loop_limits["denoise"] for a in d.arrivals} == {1, 4}


def test_workloads_are_deterministic_and_ids_unique():
    a, b = mixed_horizons(SPEC, 10, [1, 2, 3], seed=1), mixed_horizons(SPEC, 10, [1, 2, 3], seed=1)
    assert [x.request.request_id for x in a.arrivals] == [x.request.request_id for x in b.arrivals]
    assert [x.loop_limits for x in a.arrivals] == [x.loop_limits for x in b.arrivals]
    ids = [x.request.request_id for w in standard_suite(SPEC, 8) for x in w.arrivals[:1]]
    assert len(standard_suite(SPEC, 8)) == 5 and ids
    warm = {x.request.request_id for x in warmup_workload(SPEC).arrivals}
    assert not warm & {x.request.request_id for x in equal(SPEC, 50).arrivals}


def test_clock_virtual_idle_skips_instead_of_sleeping():
    c = Clock(virtual_idle=True)
    c.idle_until(100.0)
    assert c.now() >= 100.0 and c.idle >= 99.0


# ------------------------------------------------------------------ the run
@pytest.fixture(scope="module")
def report():
    cfg = BenchConfig(max_active=4, warmup=1, repeats=2)
    return run_benchmark(SPEC, standard_suite(SPEC, n=8, gap=0.001), cfg)


def test_every_executor_ran_every_workload_and_agrees(report):
    assert {r.executor for r in report.runs} == set(EXECUTORS)
    assert len(report.runs) == 5 * len(EXECUTORS)
    for r in report.runs:
        assert r.agree, (r.workload["name"], r.executor, r.mismatch)
        assert r.summary["completed"] == r.summary["requests"] == r.workload["requests"]
        assert r.summary["failed"] == 0 and r.summary["unfinished"] == 0
        assert len(r.repeats) == 2


def test_metrics_are_sane(report):
    for r in report.runs:
        s = r.summary
        assert 0 < s["latency_p50_s"] <= s["latency_p95_s"]
        assert s["ttfo_p50_s"] <= s["latency_p50_s"] + 1e-9
        assert s["requests_per_s"] > 0 and s["outputs_per_s"] > 0
        assert s["admission_wait_p50_s"] >= 0


def test_batching_shows_up_in_the_counters(report):
    cont = report.get("equal", "continuous").summary
    serial = report.get("equal", "serial_graph").summary
    cohort = report.get("equal", "fixed_cohort").summary
    assert serial["mean_batch_size"] == 1.0 and serial["max_batch_size"] == 1
    assert cont["mean_batch_size"] > 1.5 and cohort["mean_batch_size"] > 1.5
    # same work, fewer (bigger) forwards
    assert cont["evals"] == serial["evals"] and cont["forwards"] < serial["forwards"]
    assert 0 < cont["batch_occupancy"] <= 1
    assert cont["queue_wait_mean_s"] is not None and serial["queue_wait_mean_s"] is None
    assert 0 <= cont["scheduling_overhead_frac"] < 1
    assert report.get("equal", "handwritten").summary["evals"] == serial["evals"]


def test_continuous_refills_before_slowest_cohort_member_finishes():
    # cohorts wait for their slowest member and for a full cohort; continuous refills as slots free
    workload = mixed_horizons(SPEC, 8, [1, 6], gap=0, seed=2)
    report = run_benchmark(SPEC, [workload], BenchConfig(
        executors=["fixed_cohort", "continuous"], max_active=4, warmup=0))
    cont_records = {r['index']: r for r in report.get('mixed_horizons', 'continuous').records}
    cohort_records = {r['index']: r for r in report.get('mixed_horizons', 'fixed_cohort').records}
    assert cont_records[4]['admitted'] < max(cont_records[i]['finished'] for i in range(4))
    assert cohort_records[4]['admitted'] >= max(cohort_records[i]['finished'] for i in range(4))


def test_table_and_saved_files(report, tmp_path):
    table = format_table(report)
    assert "continuous" in table and "mixed_budgets" in table
    out = save_report(report, str(tmp_path / "run"), command="python -m needle.harness bench")
    data = json.load(open(os.path.join(out, "results.json")))
    assert data["spec"] == "toy_rollout" and len(data["runs"]) == len(report.runs)
    assert data["meta"]["python"] and "git_commit" in data["meta"]
    run = next(r for r in data["runs"] if r["executor"] == "continuous")
    assert run["records"] and run["traces"] and run["records"][0]["digest"]
    csv = open(os.path.join(out, "summary.csv")).read().splitlines()
    assert csv[0].startswith("workload,executor,agree") and len(csv) == len(report.runs) + 1
    assert open(os.path.join(out, "command.txt")).read().strip() == "python -m needle.harness bench"


# -------------------------------------------------------- the agreement gate
def test_disagreeing_executors_raise():
    spec = toy_spec()
    good = spec.reference_with_stream
    spec.reference_with_stream = lambda r, emit, evaluated: [v + 0.5 for v in good(r, emit, evaluated)]  # a wrong "handwritten" baseline
    with pytest.raises(BenchmarkMismatch, match="handwritten"):
        run_benchmark(spec, [equal(spec, 4)], BenchConfig(warmup=0))


def test_disagreement_can_be_reported_instead_of_raised():
    spec = toy_spec()
    good = spec.reference_with_stream
    spec.reference_with_stream = lambda r, emit, evaluated: [v + 0.5 for v in good(r, emit, evaluated)]
    rep = run_benchmark(spec, [equal(spec, 4)], BenchConfig(warmup=0, check_results=False))
    assert [r.agree for r in rep.runs if r.executor == "handwritten"] == [False]
    assert all(r.agree for r in rep.runs if r.executor != "handwritten")


def test_unknown_executor_and_missing_reference():
    with pytest.raises(ValueError):
        run_benchmark(SPEC, [equal(SPEC, 2)], BenchConfig(executors=["nope"]))
    spec = toy_spec()
    spec.reference = None  # handwritten is silently skipped when the spec has none
    rep = run_benchmark(spec, [equal(spec, 2)], BenchConfig(warmup=0))
    assert "handwritten" not in {r.executor for r in rep.runs}


def test_memory_pass_reports_peak():
    rep = run_benchmark(SPEC, [equal(SPEC, 4)], BenchConfig(warmup=0, memory=True, executors=["continuous"]))
    assert rep.runs[0].summary["peak_python_memory_mb"] > 0


def test_real_idle_waits_for_arrivals():
    wl = staggered(SPEC, 3, gap=0.02)
    rep = run_benchmark(SPEC, [wl], BenchConfig(warmup=0, virtual_idle=False, executors=["continuous"]))
    assert rep.runs[0].summary["wall_s"] >= 0.04 and rep.runs[0].summary["idle_s"] > 0.02


# ------------------------------------------------------------------- ablations
def test_each_ablation_removes_exactly_one_feature():
    # all requests arrive at once but only 4 fit, so refills start new requests at iteration 0
    # while older ones are mid-loop: mixed-step batches are possible but not forced
    wl = mixed_horizons(SPEC, 16, [1, 2, 6], gap=0.0, seed=2)
    rep = run_benchmark(SPEC, [wl], BenchConfig(
        executors=["serial_graph", "continuous", "continuous_no_batching", "continuous_same_step"],
        max_active=4, warmup=1))
    s = {r.executor: r.summary for r in rep.runs}
    assert all(r.agree for r in rep.runs)                       # same answers either way
    assert s["continuous_no_batching"]["mean_batch_size"] == 1.0 and s["continuous_no_batching"]["max_batch_size"] == 1
    assert s["continuous"]["mean_batch_size"] > 1.0
    # restricting batches to one loop position can only shrink them, never grow them
    assert s["continuous_same_step"]["mean_batch_size"] <= s["continuous"]["mean_batch_size"] + 1e-9
    assert s["continuous_same_step"]["evals"] == s["continuous"]["evals"]  # identical work
    assert s["continuous"]["forwards"] <= s["continuous_same_step"]["forwards"] <= s["continuous_no_batching"]["forwards"]


def test_same_step_ablation_only_batches_equal_iterations():
    wl = mixed_horizons(SPEC, 16, [1, 2, 6], gap=0.0, seed=2)
    cfg = BenchConfig(max_active=4, warmup=0)
    for name, expect_mixed in (("continuous_same_step", False), ("continuous", True)):
        rep = run_benchmark(SPEC, [wl], BenchConfig(**{**cfg.__dict__, "executors": [name]}))
        mixed = [t for t in rep.runs[0].traces if len({tuple(map(tuple, it)) for it in t["iterations"]}) > 1]
        assert bool(mixed) == expect_mixed, name


def test_explicit_frame_and_denoiser_units_and_every_repeat(report):
    for run in report.runs:
        assert len(run.repetition_records) == 2
        for summary in run.repeats:
            assert summary['work_counts_match']
            assert summary['outputs'] == summary['expected_outputs']
            assert summary['evals'] == summary['expected_evals']
            assert summary['peak_native_memory_mb'] is None
            assert summary['peak_device_memory_mb'] is None
    assert report.meta['output_unit'] == 'frames'
    assert report.meta['evaluation_unit'] == 'denoiser_rows'
    assert report.meta['execution_order'][0]['executors'] == list(EXECUTORS)
    assert report.meta['execution_order'][1]['executors'] == list(reversed(EXECUTORS))
    handwritten = report.get('equal', 'handwritten')
    assert all(record['first_output'] < record['finished'] for record in handwritten.records)


def test_later_repeat_disagreement_is_not_hidden():
    spec = toy_spec()
    good = spec.reference_with_stream
    calls = 0
    def changing(request, emit, evaluated):
        nonlocal calls
        calls += 1
        result = good(request, emit, evaluated)
        return [v+1 for v in result] if calls == 2 else result
    spec.reference_with_stream = changing
    with pytest.raises(BenchmarkMismatch, match='repeat 2'):
        run_benchmark(spec, [equal(spec, 1)], BenchConfig(
            executors=['handwritten', 'serial_graph'], warmup=0, repeats=2))


def test_correct_answers_with_missing_work_events_are_rejected():
    spec = toy_spec()
    good = spec.reference_with_stream
    spec.reference_with_stream = lambda r, emit, evaluated: good(r, lambda value: None, lambda rows: None)
    with pytest.raises(BenchmarkMismatch, match='work counts differ'):
        run_benchmark(spec, [equal(spec, 1)], BenchConfig(warmup=0))


def test_cuda_timing_is_rejected_before_execution():
    spec = toy_spec()
    spec.device = 'cuda'
    spec.model_factory = lambda: pytest.fail('must reject before model loading')
    with pytest.raises(NotImplementedError, match='native synchronization'):
        run_benchmark(spec, [equal(spec, 1)], BenchConfig(warmup=0))


def test_nonfinite_results_cannot_agree():
    import numpy as np
    from needle.harness.compare import difference
    for value in (np.nan, np.inf, -np.inf):
        assert difference([value], [value]) is not None


def test_occupancy_uses_batch_cap_independently_of_active_capacity():
    report = run_benchmark(SPEC, [equal(SPEC, 4)], BenchConfig(
        executors=['continuous'], max_active=4, max_batch_requests=2, warmup=0))
    summary = report.runs[0].summary
    assert summary['mean_batch_requests'] == 2
    assert summary['batch_request_capacity'] == 2
    assert summary['batch_occupancy'] == 1
