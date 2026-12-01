# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Native AIPerf workload identity, persisted configuration, and failed-measurement refusal."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from inference_suite.contracts.config import AiperfClient, ConfigError, FixedWorkload, PromptDataset
from inference_suite.contracts.report import ReportError
from inference_suite.load.aiperf import normalized_result
from inference_suite.load.fixed import ClientPass, ClientTarget, ClientTool, client_argv, run_fixed
from inference_suite.tests.test_config_contract import _FIXED
from inference_suite.tests.test_load import _fixed_round


def workload(executable="/aa/.venv/bin/aiperf"):
    return replace(
        _FIXED,
        concurrency=64,
        isl=142858,
        osl=985,
        num_prompts=320,
        num_warmups=64,
        random_range_ratio=1.0,
        aiperf=AiperfClient(executable, 112896, 1, 8, 1200),
    )


def native_result(count=320):
    result = {
        "is_complete": True,
        "was_cancelled": False,
        "error_summary": [],
        "start_time": "2026-12-01T00:00:00",
        "end_time": "2026-12-01T00:10:00",
    }
    for name, value in {
        "request_count": count,
        "completed_request_count": count,
        "request_error_rate": 0,
        "input_sequence_length": 142858,
        "output_sequence_length": 985,
        "benchmark_duration": 600,
        "output_token_throughput": count * 985 / 600,
        "input_token_throughput": count * 142858 / 600,
        "request_throughput": count / 600,
        "total_token_throughput": count * (142858 + 985) / 600,
        "request_latency": 100000,
        "time_to_first_token": 10000,
        "inter_token_latency": 90,
    }.items():
        result[name] = dict.fromkeys(("avg", "min", "max", "p50", "p90", "p99"), value)
    return result


def test_fixed_documents_preserve_native_client_and_old_documents():
    assert FixedWorkload.from_document(workload().to_document()) == workload()
    assert "aiperf" not in _FIXED.to_document()
    assert FixedWorkload.from_document(_FIXED.to_document()) == _FIXED
    with pytest.raises(ConfigError, match="shorter"):
        replace(workload(), isl=112896)
    with pytest.raises(ConfigError, match="random data"):
        replace(workload(), dataset=PromptDataset("/data/prompts.jsonl"))


def test_native_cli_preserves_total_input_and_separate_passes(tmp_path):
    target = ClientTarget("http://localhost:8000", "/model", "kimi")
    argv = client_argv(
        ClientTool("/unused", "/unused"), target, workload(), ClientPass(0, 320, tmp_path / "measured.json")
    )

    def value(name):
        return argv[argv.index(name) + 1]

    assert argv[:2] == ("/aa/.venv/bin/aiperf", "profile")
    assert int(value("--isl")) + int(value("--prefix-prompt-length")) == 142858
    assert value("--isl") == "29962"
    assert value("--request-count") == "320" and value("--concurrency") == "64"
    assert value("--random-seed") == "0" and value("--max-workers") == "8"
    assert value("--artifact-dir") == str(tmp_path / "measured")
    assert json.loads(value("--extra-inputs")) == {"ignore_eos": True, "temperature": 0}
    assert "--use-server-token-count" in argv and "--streaming" in argv


@pytest.mark.parametrize("bad", ["incomplete", "cancelled", "errors", "count", "short_output", "input_length"])
def test_invalid_native_measurements_never_become_performance_results(bad):
    raw = native_result()
    if bad == "incomplete":
        raw["is_complete"] = False
    elif bad == "cancelled":
        raw["was_cancelled"] = True
    elif bad == "errors":
        raw["error_summary"] = [{"count": 1}]
    elif bad == "count":
        raw["request_count"]["avg"] -= 1
    elif bad == "short_output":
        raw["output_sequence_length"]["min"] -= 1
    else:
        raw["input_sequence_length"]["avg"] -= 100
    with pytest.raises(ReportError):
        normalized_result(raw, workload(), 320)


def test_fixed_round_runs_native_warmup_then_measurement_and_retains_exports(tmp_path):
    executable = tmp_path / "aiperf"
    raw = native_result()
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\nfrom pathlib import Path\n"
        "argv=sys.argv[1:]\nvalue=lambda name: argv[argv.index(name)+1]\n"
        f"raw=json.loads({json.dumps(raw)!r})\n"
        "count=int(value('--request-count'))\n"
        "raw['request_count']['avg']=raw['completed_request_count']['avg']=count\n"
        "out=Path(value('--artifact-dir')); out.mkdir(parents=True)\n"
        "(out/'profile_export_aiperf.json').write_text(json.dumps(raw))\n"
        "(out/'invocation.json').write_text(json.dumps({'argv':argv,'tz':os.environ.get('TZ')}))\n"
    )
    executable.chmod(0o755)
    fixed, _ = _fixed_round(tmp_path, ClientTool("/unused", "/unused"), workload(str(executable)))
    result = run_fixed(fixed)
    assert result.stop is None and result.returncode == 0
    assert result.metrics.values["completed_requests"] == 320
    assert result.metrics.values["output_throughput"] == pytest.approx(320 * 985 / 600)
    assert result.timed.end_unix - result.timed.start_unix == 600
    client = Path(fixed.config.paths.run_dir) / "client"
    for directory, count, seed in (("warmup", "64", "1"), ("inferencex_result", "320", "0")):
        call = json.loads((client / directory / "invocation.json").read_text())
        argv = call["argv"]
        assert argv[argv.index("--request-count") + 1] == count
        assert argv[argv.index("--random-seed") + 1] == seed
        assert call["tz"] == "UTC"
