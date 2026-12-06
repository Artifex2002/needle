"""Bounded DIAMOND workload matrix, including exact odd-sized burst accounting."""
from pathlib import Path

from needle.harness import toy_spec


def test_bounded_workloads_and_arrival_schedules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'tools'))
    from diamond_benchmark import make_workloads
    spec = toy_spec()
    spec.default_loop_limits['rollout'] = 2
    names = ['equal', 'mixed_horizons', 'mixed_budgets', 'staggered', 'bursts']
    workloads = make_workloads(spec, names, requests=5, frames=2, gap=.25)
    assert [w.name for w in workloads] == names
    for workload in workloads:
        assert len(workload.arrivals) == 5
        assert len({a.request.request_id for a in workload.arrivals}) == 5
        assert all(1 <= a.loop_limits['rollout'] <= 2 and 1 <= a.loop_limits['denoise'] <= 3
                   for a in workload.arrivals)
    assert [a.time for a in workloads[3].arrivals] == [0, .25, .5, .75, 1]
    assert [a.time for a in workloads[4].arrivals] == [0, 0, .5, .5, 1]
    assert {a.loop_limits['denoise'] for a in workloads[2].arrivals} == {1, 3}
