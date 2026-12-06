"""Native allocator ownership contracts; NumPy is explicitly unsupported."""
import gc
import sys

import numpy as np
import pytest

import needle as ndl
from needle import measurement
from needle.backend_selection import BACKEND, array_api


def cpu():
    if BACKEND != 'nd' or not ndl.cpu().enabled():
        pytest.skip('native CPU extension required')
    assert hasattr(ndl.cpu().mod,'allocation_stats'), 'rebuild CPU extension for native measurement'
    return ndl.cpu()


def test_owned_buffers_views_compaction_and_peak_reset():
    device = cpu()
    gc.collect()
    base = measurement.reset_peak_allocation_stats(device)
    raw = array_api.NDArray(np.arange(128,dtype='float32').reshape(16,8),device=device)
    view = raw.permute((1,0))
    allocated = measurement.allocation_stats(device)
    assert allocated['live_bytes'] == base['live_bytes']+512
    assert allocated['live_allocations'] == base['live_allocations']+1
    del raw
    gc.collect()
    assert measurement.allocation_stats(device)['live_bytes'] == allocated['live_bytes']
    compact = view.compact()
    assert measurement.allocation_stats(device)['live_bytes'] == base['live_bytes']+1024
    reset = measurement.reset_peak_allocation_stats(device)
    assert reset['peak_bytes'] == reset['live_bytes'] == base['live_bytes']+1024
    assert reset['peak_epoch'] == base['peak_epoch']+1
    del view, compact
    gc.collect()
    end = measurement.allocation_stats(device)
    assert end['live_bytes'] == base['live_bytes']
    assert end['live_allocations'] == base['live_allocations']
    assert end['peak_bytes'] == base['live_bytes']+1024
    assert end['total_allocations']-base['total_allocations'] == 2
    assert end['total_frees']-base['total_frees'] == 2


def test_native_allocation_failure_does_not_change_live_counts():
    device = cpu()
    base = measurement.allocation_stats(device)
    with pytest.raises(OverflowError,match='byte size overflow'):
        device.Array(sys.maxsize)
    end = measurement.allocation_stats(device)
    assert end['live_bytes'] == base['live_bytes']
    assert end['live_allocations'] == base['live_allocations']
    assert end['failed_allocations'] == base['failed_allocations']+1


def test_unsupported_native_counters_are_not_estimated():
    if BACKEND == 'np':
        device = ndl.cpu()
    else:
        device = ndl.cpu_numpy()
    with pytest.raises(NotImplementedError):
        measurement.allocation_stats(device)
    with pytest.raises(NotImplementedError):
        measurement.reset_peak_allocation_stats(device)
    measurement.synchronize(device)
