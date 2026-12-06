"""CPU state-machine tests; fake events never claim GPU timing validation."""
import pytest

from needle import measurement


class Event:
    fail_wait = False
    def __init__(self):
        self.recorded = False
    def record(self):
        self.recorded = True
    def synchronize(self):
        if self.fail_wait:
            raise RuntimeError('native wait failed')
    def elapsed_ms(self, end):
        assert self.recorded and end.recorded
        return 2.5


class Device:
    Event = Event
    def __str__(self):
        return 'cuda()'
    def synchronize(self):
        pass


@pytest.fixture
def timer(monkeypatch):
    monkeypatch.setattr(measurement,'_native',lambda device,*features: Device())
    return measurement.CudaTimer()


def test_timer_requires_successful_completion_and_is_one_use(timer):
    with pytest.raises(RuntimeError,match='successfully stopped'):
        _ = timer.elapsed_ms
    with pytest.raises(RuntimeError,match='running'):
        timer.stop()
    with timer:
        pass
    assert timer.elapsed_ms == 2.5
    with pytest.raises(RuntimeError,match='one-use'):
        timer.start()
    with pytest.raises(RuntimeError,match='running'):
        timer.stop()


def test_timer_preserves_body_exception_and_has_no_result(timer):
    with pytest.raises(ValueError,match='body failure'):
        with timer:
            raise ValueError('body failure')
    with pytest.raises(RuntimeError,match='successfully stopped'):
        _ = timer.elapsed_ms


def test_native_wait_failure_cannot_produce_a_timing(timer,monkeypatch):
    monkeypatch.setattr(Event,'fail_wait',True)
    with pytest.raises(RuntimeError,match='native wait failed'):
        with timer:
            pass
    with pytest.raises(RuntimeError,match='successfully stopped'):
        _ = timer.elapsed_ms
