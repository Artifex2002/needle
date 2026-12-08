"""Explicit evidence-gated GPU benchmarking and deferred completion timestamps."""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path

from needle import measurement

ROOT=Path(__file__).resolve().parents[4]
_APPROVED=ContextVar('needle_gpu_benchmark_approved',default=False)


def approved():
    return _APPROVED.get()


def verify_evidence(path):
    path=Path(path).resolve()
    report=json.loads(path.read_text())
    if not report.get('passed') or not report.get('timing_validation_performed') or not report.get('native_payload_validation_performed'):
        raise ValueError('passing step-4 timing and payload evidence required')
    correctness=path.parent.parent/'summary.json'
    if hashlib.sha256(correctness.read_bytes()).hexdigest()!=report['correctness_summary_sha256']:
        raise ValueError('measurement/correctness report hash mismatch')
    prior=json.loads(correctness.read_text())
    if not prior.get('passed') or prior.get('tracked_changes'):
        raise ValueError('clean-source passing CUDA correctness required')
    for name,digest in prior['files_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'changed validated source/binary: {name}')
    for name,digest in report['files_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'changed measurement source/binary: {name}')
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def benchmark_scope(device,report=None):
    gpu=str(device) in ('cuda','cuda()')
    if gpu and report is None:
        raise NotImplementedError('benchmark requires tested native synchronization and a step-4 evidence report')
    if gpu:
        verify_evidence(report)
    token=_APPROVED.set(gpu)
    try:
        yield
    finally:
        _APPROVED.reset(token)


class CompletionTimeline:
    """Record readiness events without fencing each component/request.

    Resolve after final workload drain. A final GPU event is bracketed by host
    reads; elapsed GPU intervals map prior readiness events onto the host clock.
    Report bracket width + 5us allowance, not fictitious exact host timestamps.
    These are GPU-ready estimates, not HTTP/client delivery measurements.
    """
    def __init__(self,clock,device=None):
        if device is None:
            import needle as ndl
            device=ndl.cuda()
        self.clock,self.device=clock,device
        self.pending=[]
        self.calibration_width_s=0.

    def mark(self,record,field):
        enqueued=self.clock.now()
        event=self.device.Event()
        event.record()
        setattr(record,field,enqueued)
        self.pending.append((record,field,event,enqueued))

    def resolve(self,workload_wall):
        endpoint=self.device.Event()
        before=self.clock.now()
        endpoint.record()
        endpoint.synchronize()
        after=self.clock.now()
        self.calibration_width_s=after-before+10e-6
        max_adjustment=0.
        for record,field,event,enqueued in self.pending:
            elapsed=event.elapsed_ms(endpoint)/1000
            estimate=(before+after)/2-elapsed
            # Native event resolution/host correlation is approximate. Preserve
            # causal ordering; raw enqueue times and uncertainty remain visible.
            adjusted=max(enqueued,min(workload_wall,estimate))
            if abs(adjusted-estimate)>max(.001,2*self.calibration_width_s):
                raise RuntimeError('GPU/host completion clock correlation inconsistent')
            max_adjustment=max(max_adjustment,abs(adjusted-estimate))
            setattr(record,field,adjusted)
        self.calibration_width_s+=2*max_adjustment
        self.pending.clear()
