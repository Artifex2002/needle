"""CPU orchestration tests; actual GPU validation remains in the notebook."""
import json
from types import SimpleNamespace

import pytest

from needle.harness import gpu_timing


def test_events_resolve_gpu_completion_not_host_submission():
    gpu_stamps=iter([2.,3.,4.])
    waits=[]
    class Event:
        def record(self): self.stamp=next(gpu_stamps)
        def synchronize(self): waits.append(self.stamp)
        def elapsed_ms(self,end): return (end.stamp-self.stamp)*1000
    host=iter([0.,1.,4.,4.02])
    timeline=gpu_timing.CompletionTimeline(SimpleNamespace(now=lambda:next(host)),SimpleNamespace(Event=Event))
    record=SimpleNamespace(first_output=None,finished=None)
    timeline.mark(record,'first_output')
    timeline.mark(record,'finished')
    assert waits==[]
    timeline.resolve(4.1)
    assert waits==[4.]
    assert record.first_output==pytest.approx(2.01)
    assert record.finished==pytest.approx(3.01)
    assert timeline.calibration_width_s==pytest.approx(.02001)


def test_no_report_or_failed_report_cannot_enable_gpu_timing(tmp_path):
    with pytest.raises(NotImplementedError,match='evidence'):
        with gpu_timing.benchmark_scope('cuda'): pass
    path=tmp_path/'report.json'
    path.write_text(json.dumps({'passed':False}))
    with pytest.raises(ValueError,match='passing step-4'):
        with gpu_timing.benchmark_scope('cuda',path): pass
    assert not gpu_timing.approved()


def test_approval_does_not_leak_after_failure(monkeypatch):
    monkeypatch.setattr(gpu_timing,'verify_evidence',lambda path:'verified')
    with pytest.raises(RuntimeError):
        with gpu_timing.benchmark_scope('cuda','fake'):
            assert gpu_timing.approved()
            raise RuntimeError('failure')
    assert not gpu_timing.approved()


def test_gpu_harness_bookkeeping_with_fake_events(monkeypatch):
    import time
    import needle as ndl
    from needle import measurement
    from needle.harness import toy_spec
    from needle.harness.bench import BenchConfig,run_benchmark
    from needle.harness.workloads import equal
    class Event:
        def record(self): self.stamp=time.perf_counter()
        def synchronize(self): pass
        def elapsed_ms(self,end): return (end.stamp-self.stamp)*1000
    monkeypatch.setattr(gpu_timing,'verify_evidence',lambda path:'verified')
    monkeypatch.setattr(ndl,'cuda',lambda:SimpleNamespace(Event=Event),raising=False)
    monkeypatch.setattr(measurement,'synchronize',lambda device:None)
    spec=toy_spec(); spec.device='cuda'
    report=run_benchmark(spec,[equal(spec,3)],BenchConfig(warmup=0,virtual_idle=False,cuda_measurement_report='fake'))
    for run in report.runs:
        assert run.agree and run.summary['work_counts_match']
        assert run.summary['forward_time_s'] is None
        for record in run.records:
            assert record['first_output']<=record['finished']<=run.summary['wall_s']
            assert record['finished']>=record['finished_enqueued']
    assert not gpu_timing.approved()
