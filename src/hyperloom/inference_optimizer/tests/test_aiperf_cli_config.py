# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Native AIPerf workloads stay fixed across CLI binding, archival and resume."""

from pathlib import Path

import pytest
import yaml

from hyperloom.common.benchmark_config import BENCHMARK_CONFIG_ENV
from hyperloom.inference_optimizer.cli.benchmark_config import bind_benchmark, configure_benchmark
from hyperloom.inference_optimizer.cli.parser import _build_parser
from hyperloom.orchestrator.actions.executors import fixed_workload


@pytest.fixture
def workload(tmp_path, monkeypatch):
    for key in (BENCHMARK_CONFIG_ENV, "HYPERLOOM_AGENTX", "HYPERLOOM_AGENTIC_BACKEND", "INFERENCE_OPTIMIZER_EXTRA_ENV"):
        monkeypatch.delenv(key, raising=False)
    source = Path(__file__).resolve().parents[4] / "examples/kimi-sa/benchmark.yaml"
    target = tmp_path / "workload.yaml"
    target.write_bytes(source.read_bytes())
    return target


def _args(workload, *flags):
    return _build_parser().parse_args(["optimize", "--benchmark-config", str(workload), *flags])


def test_native_yaml_binds_lengths_and_preserves_the_archived_workload(workload, tmp_path):
    args = _args(workload)
    configure_benchmark(args)
    assert (args.framework, args.tp, args.conc) == ("vllm", 8, 64)
    assert (args.isl, args.osl, args.profile_osl, args.max_model_len) == (142858, 985, 985, 1048576)
    session = tmp_path / "session"
    session.mkdir()
    bind_benchmark(session, args)
    archived = session / "benchmark.yaml"
    assert archived.read_bytes() == workload.read_bytes()
    fixed = fixed_workload(yaml.safe_load(archived.read_text()))
    assert (fixed.num_prompts, fixed.num_warmups, fixed.seed, fixed.warmup_seed) == (320, 64, 0, 1)
    assert fixed.aiperf.executable == "/aa/.venv/bin/aiperf"
    resumed = _build_parser().parse_args(["optimize", "--resume-from", str(session)])
    configure_benchmark(resumed)
    assert (resumed.isl, resumed.osl, resumed.conc) == (142858, 985, 64)


@pytest.mark.parametrize(
    "flags",
    [
        ("--conc", "48"),
        ("--isl", "8192"),
        ("--profile-osl", "128"),
        ("--extra-env", "NUM_PROMPTS=1280"),
        ("--extra-env", "NUM_WARMUPS=0"),
        ("--nodes", "2"),
        ("--no-agentx-accuracy",),
    ],
)
def test_cli_cannot_silently_change_the_frozen_aiperf_experiment(workload, flags):
    with pytest.raises(ValueError):
        configure_benchmark(_args(workload, *flags))


@pytest.mark.parametrize("change", ["agentx", "profile", "prefix", "executable"])
def test_invalid_client_or_mixed_workloads_fail_before_any_session(workload, change):
    document = yaml.safe_load(workload.read_text())
    bench = document["benchmark"]
    if change == "agentx":
        bench["agentx"] = {"enabled": True}
    elif change == "profile":
        bench["profiler"]["torch_profiler"]["enabled"] = True
    elif change == "prefix":
        bench["aiperf"]["prefix_length"] = bench["envs"]["ISL"]
    else:
        bench["aiperf"]["executable"] = "relative/aiperf"
    workload.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError):
        configure_benchmark(_args(workload))
