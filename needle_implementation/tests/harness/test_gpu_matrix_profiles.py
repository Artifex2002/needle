"""CPU plan checks: reduced work keeps controls, but never impersonates standard."""

from pathlib import Path

import pytest

from needle.harness import toy_spec


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools"))
    import run_diamond_gpu_matrix
    import diamond_gpu_benchmark

    return run_diamond_gpu_matrix, diamond_gpu_benchmark


def test_existing_standard_and_smoke_plans_remain_unchanged(tools):
    matrix, _ = tools
    standard = matrix.cases("standard")
    assert len(standard) == 28
    assert {(c["active"], c["batch_cap"]) for c in standard} == {
        (1, 1),
        (4, 1),
        (4, 4),
        (8, 4),
    }
    assert all(
        (c["requests"], c["repeats"], c["frames"]) == (16, 3, 4) for c in standard
    )
    assert {c["workload"] for c in standard} == {
        "equal",
        "mixed_horizons",
        "mixed_budgets",
        "staggered",
        "bursts",
    }
    assert {c["gap"] for c in standard if c["workload"] == "staggered"} == {0.05, 0.5}
    smoke = matrix.cases("smoke")
    assert len(smoke) == 4
    assert all((c["requests"], c["repeats"], c["frames"]) == (4, 2, 2) for c in smoke)


def test_report_preserves_repeats_and_batching_controls(tools):
    matrix, _ = tools
    report = matrix.cases("report")
    assert len(report) == 12
    assert {(c["active"], c["batch_cap"]) for c in report} == {(1, 1), (4, 1), (4, 4)}
    assert all((c["requests"], c["repeats"], c["frames"]) == (8, 3, 2) for c in report)
    assert {c["workload"] for c in report} == {
        "equal",
        "mixed_horizons",
        "mixed_budgets",
        "staggered",
    }
    assert all(c["gap"] == 0.2 for c in report if c["workload"] == "staggered")


def work_rows(matrix, benchmark, profile):
    spec = toy_spec()
    total = 0
    for c in matrix.cases(profile):
        spec.default_loop_limits["rollout"] = c["frames"]
        wl = benchmark.workload(
            spec, c["workload"], c["requests"], c["frames"], c["gap"]
        )
        assert len(wl.arrivals) == c["requests"]
        assert len({a.request.request_id for a in wl.arrivals}) == c["requests"]
        total += sum(spec.work_counts(a.request)["evals"] for a in wl.arrivals)
        if profile == "report" and c["workload"] == "mixed_horizons":
            assert {a.loop_limits["rollout"] for a in wl.arrivals} == {1, 2}
        if profile == "report" and c["workload"] == "mixed_budgets":
            assert {a.loop_limits["denoise"] for a in wl.arrivals} == {1, 3}
    return total


def test_report_reduces_declared_work_without_changing_evaluation_counts(tools):
    matrix, benchmark = tools
    standard = work_rows(matrix, benchmark, "standard")
    report = work_rows(matrix, benchmark, "report")
    # Counts concern declared denoiser rows, not a claim about elapsed speedup.
    assert 0 < report < standard * 0.2


def test_unknown_profile_cannot_silently_select_standard(tools):
    matrix, _ = tools
    with pytest.raises(ValueError, match="unknown benchmark profile"):
        matrix.cases("typo")
