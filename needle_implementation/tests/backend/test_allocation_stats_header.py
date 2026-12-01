"""Compile shared native accounting in isolation and exercise concurrent snapshots."""
from pathlib import Path
import shutil
import subprocess

import pytest

SRC=Path(__file__).resolve().parents[2]/'src'


def test_native_accounting_snapshots_are_atomic_and_failed_frees_stay_live(tmp_path):
    compiler=shutil.which('c++')
    if compiler is None:
        pytest.skip('C++ compiler unavailable')
    source=tmp_path/'stats.cc'
    source.write_text(r'''
#include "allocation_stats.h"
#include <cassert>
#include <thread>
#include <vector>
int main() {
  needle::AllocationStats stats;
  std::vector<std::thread> threads;
  for (int t=0;t<4;++t) threads.emplace_back([&] {
    for (int i=0;i<5000;++i) { stats.allocated(16); stats.freed(16); }
  });
  for (int i=0;i<1000;++i) {
    auto s=stats.snapshot();
    assert(s.total_allocations-s.total_frees==s.live_allocations);
    assert(s.live_bytes==16*s.live_allocations);
    assert(s.peak_bytes>=s.live_bytes);
    stats.reset_peak();
  }
  for (auto& thread:threads) thread.join();
  auto s=stats.snapshot();
  assert(s.live_bytes==0 && s.live_allocations==0);
  assert(s.total_allocations==20000 && s.total_frees==20000);
  stats.allocated(16);
  stats.free_failed();
  s=stats.snapshot();
  assert(s.live_bytes==16 && s.failed_frees==1);
  stats.freed(16);
  assert(stats.snapshot().live_bytes==0);
}
''')
    binary=tmp_path/'stats'
    subprocess.run([compiler,'-std=c++11','-pthread','-I',str(SRC),str(source),'-o',str(binary)],check=True,capture_output=True,text=True,timeout=60)
    subprocess.run([str(binary)],check=True,capture_output=True,text=True,timeout=30)
