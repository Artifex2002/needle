"""Native diagnostics, separate from execution and benchmark policy.

Array payload counters cover backend-owned buffers, not process RSS, allocator
padding, NumPy buffers or CUDA context/event memory. Peak resets are process-wide
(per CUDA device) and must not overlap independent measurement sessions.
"""
import math

from .backend_selection import BACKEND


def _device(device):
    if isinstance(device, str):
        from . import cpu
        if device in ('cpu','cpu()','needle.cpu()'):
            return cpu()
        if device in ('cuda','cuda()') and BACKEND == 'nd':
            from . import cuda
            return cuda()
        raise NotImplementedError(f'native measurement unavailable for {device}')
    return device


def _native(device, *features):
    device = _device(device)
    if BACKEND != 'nd' or not device.enabled():
        raise NotImplementedError('native measurement requires a built NDArray backend')
    if any(not hasattr(device.mod, feature) for feature in features):
        raise NotImplementedError('native measurement API missing; rebuild the backend')
    return device


def synchronize(device='cuda'):
    """Fence device work without copying tensors to the host; CPU is synchronous."""
    resolved = _device(device)
    if str(resolved) in ('cpu()','cpu_numpy()','needle.cpu()'):
        return
    _native(resolved,'synchronize').synchronize()


def allocation_stats(device='cpu'):
    """Snapshot native Array payload ownership; views are not new allocations."""
    return dict(_native(device,'allocation_stats').allocation_stats())


def reset_peak_allocation_stats(device='cpu'):
    """Set peak to current live ownership; never zero pre-existing live bytes."""
    return dict(_native(device,'reset_peak_allocation_stats').reset_peak_allocation_stats())


def memory_info(device='cuda'):
    """Driver free/total memory at query time; distinct from own Array counters."""
    return dict(_native(device,'memory_info').memory_info())


class CudaTimer:
    """One-use default-stream event envelope, not per-kernel or per-request time.

    Own kernels currently all use stream 0. Host submission gaps and unrelated
    work interleaved on that stream can enter the interval. No Tensor.numpy is
    called. Wall-clock service latency must be measured separately. This API
    does not enable the benchmark harness before GPU validation.
    """
    def __init__(self, device='cuda', *, drain=True):
        self.device = _native(device,'Event','synchronize')
        if str(self.device) != 'cuda()':
            raise ValueError('CudaTimer requires CUDA')
        self.drain = drain
        self._state = 'new'
        self._start = self.device.Event()
        self._end = self.device.Event()
        self._elapsed = None

    def start(self):
        if self._state != 'new':
            raise RuntimeError('CudaTimer is one-use and has already started')
        self._state = 'failed'
        if self.drain:
            synchronize(self.device)
        self._start.record()
        self._state = 'running'
        return self

    def stop(self):
        if self._state != 'running':
            raise RuntimeError('CudaTimer must be running before stop')
        self._state = 'failed'
        self._end.record()
        self._end.synchronize()
        elapsed = float(self._start.elapsed_ms(self._end))
        if not math.isfinite(elapsed) or elapsed < 0:
            raise RuntimeError('invalid native CUDA event interval')
        self._elapsed = elapsed
        self._state = 'stopped'
        return elapsed

    @property
    def elapsed_ms(self):
        if self._state != 'stopped':
            raise RuntimeError('elapsed time requires a successfully stopped timer')
        return self._elapsed

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is None:
            self.stop()
        else:
            self._state = 'failed'  # preserve the body exception; no bogus timing
        return False
