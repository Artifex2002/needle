"""Explicit opt-in CUDA test selection; ordinary CPU coverage is unchanged."""
import os

import needle as ndl
from needle.backend_selection import BACKEND


def requested_device(default):
    target = os.environ.get('NEEDLE_TEST_DEVICE')
    if target is None:
        return default
    if target != 'cuda':
        raise ValueError('NEEDLE_TEST_DEVICE must be cuda or unset')
    if BACKEND != 'nd' or not ndl.cuda().enabled():
        raise RuntimeError('CUDA tests requested but the compiled CUDA backend is unavailable')
    return ndl.cuda()


def devices():
    if os.environ.get('NEEDLE_TEST_DEVICE') is not None:
        return [requested_device(None)]
    if BACKEND == 'np':
        return [ndl.cpu()]
    return [ndl.cpu_numpy()]+([ndl.cpu()] if ndl.cpu().enabled() else [])
