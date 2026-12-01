# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Validate all worker traces and rank kernels by summed GPU duration."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import re


def read_worker(path):
    before = path.stat()
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        trace = json.load(stream)
    if "baseTimeNanoseconds" not in trace:
        raise ValueError(f"{path.name}: missing epoch mapping")
    base = int(trace["baseTimeNanoseconds"])
    kernels, devices, starts, ends = {}, set(), [], []
    for event in trace["traceEvents"]:
        if event.get("cat") != "kernel" or event.get("dur", 0) <= 0:
            continue
        devices.add(int(event["args"]["device"]))
        start = base + round(event["ts"] * 1000)
        starts.append(start)
        ends.append(start + round(event["dur"] * 1000))
        durations = kernels.setdefault(event["name"], [])
        durations.append(float(event["dur"]))
    if len(devices) != 1 or not kernels:
        raise ValueError(f"{path.name}: require exactly one GPU and nonzero kernels")
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"{path.name}: trace changed while being parsed")
    worker = {
        "file": path.name,
        "bytes": before.st_size,
        "device": next(iter(devices)),
        "first_ns": min(starts),
        "last_ns": max(ends),
        "kernel_calls": len(starts),
    }
    return worker, kernels


def validate(results, minimum_seconds):
    control = json.loads((results / "profile-control.json").read_text())
    if control["status"] != "exported":
        raise ValueError("Profile export did not complete")
    profile = json.loads((results / "measured/profile_export_aiperf.json").read_text())
    if not profile["is_complete"] or profile["was_cancelled"] or profile["error_summary"]:
        raise ValueError("Measured workload was incomplete or had errors")
    if profile["request_count"]["avg"] != 320 or profile["request_error_rate"]["avg"] != 0:
        raise ValueError("Expected 320 successful measured requests")
    log = (results / "measured/logs/aiperf.log").read_text(errors="replace")
    phases = re.findall(r"PhaseRecordsStats\(phase=CreditPhase.PROFILING,.*?start_ns=(\d+), sent_end_ns=(\d+)", log)
    if len(phases) != 1:
        raise ValueError("Expected exactly one completed measured phase")
    begin, end = map(int, phases[0])
    paths = sorted((results / "profiles/torch").rglob("*.trace.json*"))
    if len(paths) != 8:
        raise ValueError(f"Expected eight complete worker traces; found {len(paths)}")
    workers, kernels = [], {}
    for path in paths:
        worker, observed = read_worker(path)
        if not begin <= worker["first_ns"] <= worker["last_ns"] <= end:
            raise ValueError(f"{path.name}: capture extends outside measured sending")
        workers.append(worker)
        for name, durations in observed.items():
            kernels.setdefault(name, []).extend(durations)
        print(json.dumps(worker), flush=True)
    if {w["device"] for w in workers} != set(range(8)):
        raise ValueError("Worker traces do not cover GPU devices 0 through 7")
    common = (min(w["last_ns"] for w in workers) - max(w["first_ns"] for w in workers)) / 1e9
    if common < minimum_seconds:
        raise ValueError(f"Only {common:.3f} seconds common GPU extent; require {minimum_seconds}")
    return {
        "status": "passed",
        "workers": workers,
        "common_seconds": common,
        "measured_sending_interval_ns": [begin, end],
        "limits": "Summed GPU duration is not E2E time; extent does not prove gap-free graph replay coverage.",
    }, kernels


def ranked_rows(kernels):
    total = sum(sum(values) for values in kernels.values())
    cumulative = 0
    rows = []
    for rank, (name, durations) in enumerate(sorted(kernels.items(), key=lambda item: sum(item[1]), reverse=True), 1):
        elapsed = sum(durations)
        share = 100 * elapsed / total
        cumulative += share
        rows.append(
            {
                "rank": rank,
                "kernel": name,
                "calls": len(durations),
                "total_gpu_ms": elapsed / 1000,
                "gpu_time_percent": share,
                "cumulative_percent": cumulative,
                "mean_us": elapsed / len(durations),
                "min_us": min(durations),
                "max_us": max(durations),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--minimum-seconds", type=float, default=20)
    args = parser.parse_args()
    validation = args.results / "profile-validation.json"
    try:
        report, kernels = validate(args.results, args.minimum_seconds)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        validation.write_text(json.dumps({"status": "failed", "error": str(exc)}, indent=2) + "\n")
        raise
    validation.write_text(json.dumps(report, indent=2) + "\n")
    rows = ranked_rows(kernels)
    with (args.results / "all-kernels.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.results / "top-10-kernels.json").write_text(json.dumps(rows[:10], indent=2) + "\n")
    print(json.dumps({"validation": report, "top_10": rows[:10]}, indent=2))


if __name__ == "__main__":
    main()
