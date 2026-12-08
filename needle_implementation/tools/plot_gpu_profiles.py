"""Plot instrumented diagnostics separately from uninstrumented benchmark charts."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_profiles(root):
    records = json.loads((root / "progress.json").read_text())
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    rows = []
    spans = []
    for index, record in enumerate(records):
        case = f"{index:02d}-{record['mode']}-{record['workload']}"
        folder = root / case
        rows.append(
            dict(
                case=case,
                host_passed=record["stages"]["host"]["passed"],
                native_passed=record["stages"]["native"]["passed"],
                nsight_status=record["nsight"]["status"],
            )
        )
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
        for ax, phase, filename, key in [
            (axes[0], "host", "host.csv", "self_wall_s"),
            (axes[1], "native", "native_calls.csv", "host_wall_s"),
        ]:
            source = folder / phase / filename
            totals = {}
            if source.exists() and record["stages"][phase]["passed"]:
                with source.open() as stream:
                    for row in csv.DictReader(stream):
                        label = (
                            (
                                row["function"]
                                + " @ "
                                + Path(row["file"]).name
                                + ":"
                                + row["line"]
                            )
                            if phase == "host"
                            else row["api"]
                        )
                        totals[label] = totals.get(label, 0.0) + float(row[key])
            top = sorted(totals.items(), key=lambda item: item[1], reverse=True)[:8][
                ::-1
            ]
            ax.barh(
                [name for name, value in top], [1000 * value for name, value in top]
            )
            ax.set_title(
                "Python/native call self wall time"
                if phase == "host"
                else "Native bindings (shapes combined)"
            )
            ax.set_xlabel("Instrumented wall time (ms), including waits")
            if not top:
                ax.text(
                    0.5,
                    0.5,
                    "No passing profile available",
                    ha="center",
                    transform=ax.transAxes,
                )
        fig.suptitle(
            case
            + " — diagnostic replays; not benchmark latency or pure CPU/GPU compute time"
        )
        for extension in ["png", "svg"]:
            fig.savefig(figures / (case + "." + extension), dpi=160)
        plt.close(fig)
        activity = folder / "activity_span.json"
        if activity.exists():
            data = json.loads(activity.read_text())
            for device, span in data.get("devices", {}).items():
                if span["available"]:
                    spans.append((case + " / device " + device, span))
    with (root / "profile_coverage.csv").open("w") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["case", "host_passed", "native_passed", "nsight_status"]
        )
        writer.writeheader()
        writer.writerows(rows)
    if spans:
        fig, ax = plt.subplots(
            figsize=(12, max(4, len(spans) * 0.55)), layout="constrained"
        )
        names = [name for name, span in spans]
        covered = [s["activity_union_ns"] / 1e9 for name, s in spans]
        uncovered = [s["uncovered_within_observed_span_ns"] / 1e9 for name, s in spans]
        ax.barh(names, covered, label="Union of captured kernels/copies/memsets")
        ax.barh(names, uncovered, left=covered, label="Uncovered inside observed span")
        ax.set_xlabel(
            "Seconds between first and last captured activity; excludes capture head/tail"
        )
        ax.set_title(
            "Nsight observed activity coverage — uncovered time does not prove hardware idleness"
        )
        ax.legend(loc="upper right")
        for extension in ["png", "svg"]:
            fig.savefig(figures / ("activity-span." + extension), dpi=160)
        plt.close(fig)
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print("Profile cases plotted:", plot_profiles(parser.parse_args().root))
