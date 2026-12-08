"""CPU tests for profile interpretation; no GPU collection here."""

import importlib.util
from pathlib import Path
import sqlite3

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"
spec = importlib.util.spec_from_file_location(
    "nsight_summary", TOOLS / "nsight_summary.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_overlapping_kernel_and_copy_time_is_not_double_counted():
    r = module.activity_span([(10, 20), (15, 30), (40, 45)])
    assert r["observed_span_ns"] == 35
    assert r["activity_union_ns"] == 25
    assert r["uncovered_within_observed_span_ns"] == 10
    assert r["largest_uncovered_gaps"] == [dict(start_ns=30, end_ns=40, duration_ns=10)]


def test_no_activity_is_unavailable_not_zero_idle():
    assert not module.activity_span([])["available"]
    with pytest.raises(ValueError, match="negative"):
        module.activity_span([(3, 2)])


def test_sqlite_device_timelines_are_separate(tmp_path):
    path = tmp_path / "capture.sqlite"
    with sqlite3.connect(path) as c:
        c.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER,end INTEGER,deviceId INTEGER)"
        )
        c.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?)",
            [(10, 20, 0), (15, 30, 0), (100, 110, 1)],
        )
    before = path.read_bytes()
    r = module.summarize_sqlite(path)
    assert r["devices"]["0"]["activity_union_ns"] == 20
    assert r["devices"]["1"]["observed_span_ns"] == 10
    assert path.read_bytes() == before


def test_unsupported_schema_does_not_invent_gpu_usage(tmp_path):
    path = tmp_path / "empty.sqlite"
    with sqlite3.connect(path) as c:
        c.execute("CREATE TABLE unrelated (x INTEGER)")
    assert not module.summarize_sqlite(path)["available"]
