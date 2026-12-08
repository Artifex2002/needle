"""Read-only activity-span summaries; uncovered gaps are not hardware utilization."""

import sqlite3
from pathlib import Path
from urllib.parse import quote


def activity_span(intervals):
    intervals = sorted((int(a), int(b)) for a, b in intervals)
    if any(b < a for a, b in intervals):
        raise ValueError("negative activity interval")
    intervals = [(a, b) for a, b in intervals if b > a]
    if not intervals:
        return dict(available=False, reason="no positive-duration GPU activities")
    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    span = merged[-1][1] - merged[0][0]
    busy = sum(b - a for a, b in merged)
    gaps = [
        dict(
            start_ns=merged[i - 1][1],
            end_ns=merged[i][0],
            duration_ns=merged[i][0] - merged[i - 1][1],
        )
        for i in range(1, len(merged))
    ]
    return dict(
        available=True,
        activity_count=len(intervals),
        observed_span_ns=span,
        activity_union_ns=busy,
        uncovered_within_observed_span_ns=span - busy,
        largest_uncovered_gaps=sorted(
            gaps, key=lambda r: r["duration_ns"], reverse=True
        )[:20],
    )


def summarize_sqlite(path):
    uri = "file:" + quote(str(Path(path).resolve()), safe="/") + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        tables = {
            r[0]
            for r in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        rows = []
        used = []
        for table in [
            "CUPTI_ACTIVITY_KIND_KERNEL",
            "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL",
            "CUPTI_ACTIVITY_KIND_MEMCPY",
            "CUPTI_ACTIVITY_KIND_MEMSET",
        ]:
            if table not in tables:
                continue
            columns = {
                r[1] for r in connection.execute(f'PRAGMA table_info("{table}")')
            }
            if not {"start", "end"} <= columns:
                continue
            device = "deviceId" if "deviceId" in columns else None
            query = f'SELECT start,end,{device if device else "NULL"} FROM "{table}"'
            rows.extend(connection.execute(query).fetchall())
            used.append(table)
    if not used:
        return dict(
            available=False,
            reason="no supported GPU activity tables in this Nsight version",
        )
    ids = sorted({str(r[2]) if r[2] is not None else "unspecified" for r in rows})
    # A trace with unspecified-device copy rows cannot safely be merged into
    # multiple GPU timelines. Preserve those rows as a separately scoped group.
    groups = {
        device: activity_span(
            [
                (a, b)
                for a, b, d in rows
                if (str(d) if d is not None else "unspecified") == device
            ]
        )
        for device in ids
    }
    return dict(
        available=any(v["available"] for v in groups.values()),
        tables=used,
        devices=groups,
        scope="union of captured kernels/copies/memsets, first to last observed activity per device; excludes capture head/tail, uncaptured activity and other processes; gaps do not prove hardware idleness",
    )
