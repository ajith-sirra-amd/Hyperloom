# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Native AIPerf fixed load and normalization of its saved metrics for a serving round."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from inference_suite.contracts.config import FixedWorkload
from inference_suite.contracts.report import ReportError

if TYPE_CHECKING:
    from inference_suite.load.fixed import ClientPass, ClientTarget

CLIENT_ENV = {
    "AIPERF_DATASET_CONFIGURATION_TIMEOUT": "1200",
    "AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT": "1260",
    "AIPERF_WORKER_SESSION_CACHE_MAX_ENTRIES": "64",
    "TZ": "UTC",
}
EXPORT_NAME = "profile_export_aiperf.json"


def client_argv(target: ClientTarget, workload: FixedWorkload, client_pass: ClientPass) -> tuple[str, ...]:
    """Invoke the installed executable; total ISL includes the shared prefix."""
    client = workload.aiperf
    if client is None or client_pass.result is None:
        raise ValueError("AIPerf needs its client configuration and an artifact destination for every pass")
    argv = [
        client.executable,
        "profile",
        "--url",
        target.base_url,
        "--model",
        target.served_model_name,
        "--endpoint-type",
        "completions",
        "--streaming",
        "--tokenizer",
        target.model_path,
        "--prompt-corpus",
        "random",
        "--random-corpus-style",
        "vllm",
        "--isl",
        str(workload.isl - client.prefix_length),
        "--isl-stddev",
        "0",
        "--osl",
        str(workload.osl),
        "--osl-stddev",
        "0",
        "--num-prefix-prompts",
        str(client.prefix_count),
        "--prefix-prompt-length",
        str(client.prefix_length),
        "--concurrency",
        str(workload.concurrency),
        "--max-workers",
        str(client.max_workers),
        "--extra-inputs",
        '{"ignore_eos":true,"temperature":0}',
        "--use-server-token-count",
        "--request-timeout-seconds",
        str(client.request_timeout_sec),
        "--failed-request-threshold",
        "0.01",
        "--no-gpu-telemetry",
        "--ui",
        "none",
        "--server-metrics-formats",
        "json",
        "jsonl",
        "--random-seed",
        str(client_pass.seed),
        "--request-count",
        str(client_pass.num_prompts),
        "--artifact-dir",
        str(client_pass.result.with_suffix("")),
    ]
    if workload.trust_remote_code:
        argv.append("--tokenizer-trust-remote-code")
    return tuple(argv)


def _metric(document: Mapping[str, object], name: str, stat: str = "avg") -> float:
    record = document.get(name)
    value = record.get(stat) if isinstance(record, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ReportError(f"AIPerf has no finite {name}.{stat}")
    return float(value)


def _epoch(value: object) -> float:
    if not isinstance(value, str):
        raise ReportError("AIPerf has no phase timestamp")
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ReportError(f"invalid AIPerf phase timestamp: {value}") from exc
    # The native client runs with TZ=UTC; this release exports naive ISO timestamps.
    return stamp.replace(tzinfo=timezone.utc).timestamp() if stamp.tzinfo is None else stamp.timestamp()


def normalized_result(document: Mapping[str, object], workload: FixedWorkload, expected: int) -> dict[str, object]:
    """Require a complete, successful fixed-length pass before exposing performance metrics."""
    if document.get("is_complete") is not True or document.get("was_cancelled") is not False:
        raise ReportError("AIPerf did not complete the measured pass")
    if document.get("error_summary") != [] or _metric(document, "request_error_rate") != 0:
        raise ReportError("AIPerf reported request errors")
    if any(_metric(document, name) != expected for name in ("request_count", "completed_request_count")):
        raise ReportError("AIPerf successful request count differs from the requested count")
    if abs(_metric(document, "input_sequence_length") - workload.isl) > 4:
        raise ReportError("AIPerf input length differs from the fixed workload")
    if any(_metric(document, "output_sequence_length", stat) != workload.osl for stat in ("min", "max")):
        raise ReportError("AIPerf output length differs from the fixed workload")
    result = {
        "num_prompts": expected,
        "completed": expected,
        "benchmark_outcome": {"failed": 0},
        "duration": _metric(document, "benchmark_duration"),
        "output_throughput": _metric(document, "output_token_throughput"),
        "input_throughput": _metric(document, "input_token_throughput"),
        "request_throughput": _metric(document, "request_throughput"),
        "total_token_throughput": _metric(document, "total_token_throughput"),
        "total_input_tokens": round(_metric(document, "input_sequence_length") * expected),
        "total_output_tokens": round(_metric(document, "output_sequence_length") * expected),
        "mean_e2el_ms": _metric(document, "request_latency"),
        "p99_e2el_ms": _metric(document, "request_latency", "p99"),
        "benchmark_start_time_unix": _epoch(document.get("start_time")),
        "benchmark_end_time_unix": _epoch(document.get("end_time")),
    }
    for native, normalized in (("time_to_first_token", "ttft"), ("inter_token_latency", "tpot")):
        for stat, output in (("avg", "mean"), ("p50", "median"), ("p90", "p90"), ("p99", "p99")):
            result[f"{output}_{normalized}_ms"] = _metric(document, native, stat)
    return result


def save_result(path: Path, workload: FixedWorkload, expected: int) -> None:
    """Keep native exports and save the standard serving-result document beside them."""
    source = path.with_suffix("") / EXPORT_NAME
    try:
        document = json.loads(source.read_text())
    except (OSError, ValueError) as exc:
        raise ReportError(f"cannot read AIPerf export {source}: {exc}") from exc
    if not isinstance(document, Mapping):
        raise ReportError(f"AIPerf export {source} must hold an object")
    result = normalized_result(document, workload, expected)
    path.write_text(json.dumps(result, indent=2) + "\n")
