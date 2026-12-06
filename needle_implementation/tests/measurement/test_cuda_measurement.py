"""User-run GPU validation of measurement mechanisms, not a speed benchmark."""
from contextlib import ExitStack
import gc
import os
import sys
import time
from unittest.mock import patch

import numpy as np
import pytest

from devices import requested_device
import needle as ndl
from needle import measurement
from needle.backend_selection import array_api

pytestmark = pytest.mark.skipif(os.environ.get('NEEDLE_TEST_DEVICE') != 'cuda',
                                reason='requires explicit user-run CUDA measurement campaign')


def gpu():
    return requested_device(None)


def test_event_contract_requires_recording_and_successful_completion():
    device = gpu()
    start,end = device.Event(),device.Event()
    with pytest.raises(ValueError,match='recorded'):
        start.query()
    with pytest.raises(ValueError,match='recorded'):
        start.synchronize()
    with pytest.raises(ValueError,match='recorded'):
        start.elapsed_ms(end)
    start.record()
    end.record()
    end.synchronize()
    assert start.query() and end.query()
    assert start.elapsed_ms(end) >= 0


def test_allocation_payload_counts_views_and_reset():
    device = gpu()
    gc.collect()
    measurement.synchronize(device)
    base = measurement.reset_peak_allocation_stats(device)
    raw = array_api.NDArray(np.arange(128,dtype='float32').reshape(16,8),device=device)
    view = raw.permute((1,0))
    assert measurement.allocation_stats(device)['live_bytes'] == base['live_bytes']+512
    del raw
    gc.collect()
    assert measurement.allocation_stats(device)['live_allocations'] == base['live_allocations']+1
    compact = view.compact()
    measurement.synchronize(device)
    reset = measurement.reset_peak_allocation_stats(device)
    assert reset['live_bytes'] == reset['peak_bytes'] == base['live_bytes']+1024
    assert reset['peak_epoch'] == base['peak_epoch']+1
    del view, compact
    gc.collect()
    measurement.synchronize(device)
    end = measurement.allocation_stats(device)
    assert end['live_bytes'] == base['live_bytes']
    assert end['live_allocations'] == base['live_allocations']
    assert end['total_allocations']-base['total_allocations'] == 2
    assert end['total_frees']-base['total_frees'] == 2
    assert end['failed_frees'] == base['failed_frees']


def test_overflow_is_rejected_without_changing_live_bytes():
    device = gpu()
    base = measurement.allocation_stats(device)
    with pytest.raises(OverflowError,match='byte size overflow'):
        device.Array(sys.maxsize)
    end = measurement.allocation_stats(device)
    assert end['live_bytes'] == base['live_bytes']
    assert end['failed_allocations'] == base['failed_allocations']+1


def test_driver_memory_info_is_separate_and_finite():
    info = measurement.memory_info(gpu())
    assert info['total_bytes'] > 0
    assert 0 <= info['free_bytes'] <= info['total_bytes']
    assert info['device_id'] == measurement.allocation_stats(gpu())['device_id']


def test_event_interval_and_fences_without_tensor_readback():
    device = gpu()
    rng = np.random.default_rng(441)
    a = rng.uniform(.1,.2,(256,256)).astype('float32')
    b = rng.uniform(.1,.2,(256,256)).astype('float32')
    x,y = ndl.Tensor(a,device=device,requires_grad=False),ndl.Tensor(b,device=device,requires_grad=False)
    def forbidden(*unused):
        raise AssertionError('measurement attempted output-to-host readback')
    with ExitStack() as stack:
        stack.enter_context(patch.object(ndl.Tensor,'numpy',forbidden))
        stack.enter_context(patch.object(array_api.NDArray,'numpy',forbidden))
        measurement.synchronize(device)
        wall_start = time.perf_counter()
        timer = measurement.CudaTimer(device,drain=False)
        with timer:
            for _ in range(32):
                out = x@y
        measurement.synchronize(device)
        wall_ms = (time.perf_counter()-wall_start)*1000
    assert timer.elapsed_ms > 0
    # Events bracket the same completed work inside the wall envelope. Allow
    # 1ms resolution/clock margin; no fragile minimum speed or ratio assertion.
    assert timer.elapsed_ms <= wall_ms+1
    np.testing.assert_allclose(out.numpy(),a.astype('float64')@b.astype('float64'),rtol=1e-4,atol=1e-4)


def test_timing_api_does_not_enable_unvalidated_benchmarks():
    from needle.harness.bench import sync_device
    with pytest.raises(NotImplementedError,match='native synchronization'):
        sync_device('cuda()')
