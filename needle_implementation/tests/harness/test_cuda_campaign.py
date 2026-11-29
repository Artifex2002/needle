"""CPU tests for CUDA campaign bookkeeping; never launch a CUDA experiment."""
import importlib.util
from pathlib import Path
import sys

import pytest

from devices import requested_device

TOOLS = Path(__file__).resolve().parents[2]/'tools'
spec = importlib.util.spec_from_file_location('diamond_cuda_check',TOOLS/'diamond_cuda_check.py')
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)


def test_skipped_cuda_cases_do_not_count_as_execution(tmp_path):
    path = tmp_path/'tests.xml'
    path.write_text('''<testsuites><testsuite>
      <testcase classname="cuda.test_kernels" name="test_allocation"><skipped/></testcase>
      <testcase name="test_state[cuda()]"><skipped/></testcase>
      <testcase name="test_state[cpu()]"/>
      </testsuite></testsuites>''')
    result = campaign.summarize_junit(path)
    assert result['executed_cuda_parameter_cases'] == result['executed_cuda_kernel_cases'] == 0
    assert result['skipped'] == 2


def test_cuda_failures_remain_failures_in_junit(tmp_path):
    path = tmp_path/'tests.xml'
    path.write_text('''<testsuites><testsuite>
      <testcase classname="cuda.test_kernels" name="test_allocation"><failure/></testcase>
      <testcase name="test_state[cuda()]"/>
      </testsuite></testsuites>''')
    result = campaign.summarize_junit(path)
    assert result['failed'] == 1
    assert result['executed_cuda_parameter_cases'] == result['executed_cuda_kernel_cases'] == 1


def test_failed_subprocess_keeps_complete_log_and_exit_status(tmp_path):
    result = campaign.run_step('broken',[sys.executable,'-c',"print('evidence'); raise SystemExit(3)"],
                               tmp_path,{},cwd=tmp_path)
    assert not result['passed'] and result['returncode'] == 3
    assert 'evidence' in (tmp_path/'broken.log').read_text()


def test_cuda_selection_cannot_silently_fall_back(monkeypatch):
    import devices
    monkeypatch.setenv('NEEDLE_TEST_DEVICE','cuda')
    monkeypatch.setattr(devices,'BACKEND','np')
    with pytest.raises(RuntimeError,match='unavailable'):
        requested_device(None)
    monkeypatch.setenv('NEEDLE_TEST_DEVICE','typo')
    with pytest.raises(ValueError,match='cuda or unset'):
        requested_device(None)
