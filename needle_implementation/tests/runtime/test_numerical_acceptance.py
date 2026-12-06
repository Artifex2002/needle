"""Acceptance must reject errors away from a legitimate quantization boundary."""
import importlib.util
from pathlib import Path
import sys

import numpy as np

TOOLS = Path(__file__).resolve().parents[2]/'tools'
sys.path.insert(0,str(TOOLS))
spec = importlib.util.spec_from_file_location('diamond_acceptance',TOOLS/'diamond_acceptance.py')
acceptance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(acceptance)


def q(code):
    return np.array([code/255*2-1],dtype='float32')


def test_boundary_crossing_is_explicitly_allowed_and_reported():
    boundary = np.array([2*100/255-1],dtype='float64')
    check = acceptance.quantized_check(boundary,q(100),boundary-1e-7,boundary,q(99))
    assert check['passed'] and not check['strict_codes_equal']
    assert check['different_codes'] == 1


def test_wrong_bin_away_from_boundary_is_rejected():
    center = np.array([2*100.5/255-1],dtype='float64')
    assert not acceptance.quantized_check(center,q(101),center,center,q(100))['passed']


def test_multiple_codes_nonfinite_and_off_grid_are_rejected():
    center = np.array([0.],dtype='float64')
    for value in (q(130),np.array([np.nan]),np.array([0.])):
        assert not acceptance.quantized_check(center,value,center,center,q(127))['passed']
    assert not acceptance.comparison(np.array([np.inf]),center,center)['passed']


def test_precision_budget_does_not_hide_strict_failure():
    ref64 = np.array([0.])
    ref32 = np.array([2e-5])
    check = acceptance.comparison(np.array([-2e-5]),ref32,ref64)
    assert check['passed'] and not check['strict32_pass']
    assert not acceptance.comparison(np.array([1e-3]),ref32,ref64)['passed']


def test_full_bin_uncertainty_is_rejected():
    value = np.array([0.])
    assert not acceptance.quantized_check(value,q(127),value+0.01,value,q(127))['passed']
