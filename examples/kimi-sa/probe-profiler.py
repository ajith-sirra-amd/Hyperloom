# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Check native Torch GPU trace coverage for eager kernels and graph replay."""

import argparse
from collections import Counter
import ctypes
import json
from pathlib import Path

import torch
import torch.multiprocessing as mp


def profiler_environment():
    libc = ctypes.CDLL(None)
    libc.getenv.argtypes = [ctypes.c_char_p]
    libc.getenv.restype = ctypes.c_char_p
    names = (
        "ROCPROFILER_REGISTER_LIBRARY",
        "ROCPROFILER_SET_ROCPROFILER_REGISTER_LIBRARY",
        "HSA_TOOLS_ROCPROFILER_V1_TOOLS",
    )
    return {name: (value.decode() if (value := libc.getenv(name.encode())) else None) for name in names}


def inspect_trace(path, expected_device):
    trace = json.loads(path.read_text())
    categories = Counter(event.get("cat", "metadata") for event in trace["traceEvents"])
    kernels = [event for event in trace["traceEvents"] if event.get("cat") == "kernel" and event.get("dur", 0) > 0]
    devices = sorted({event.get("args", {}).get("device") for event in kernels}, key=str)
    return {
        "trace": path.name,
        "expected_device": expected_device,
        "categories": dict(categories),
        "kernel_calls": len(kernels),
        "kernel_devices": devices,
        "sample_kernels": [event["name"] for event in kernels[:3]],
        "passed": bool(kernels) and devices == [expected_device],
    }


def worker(rank, output):
    output = Path(output)
    environment = profiler_environment()
    (output / f"rank-{rank}-environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    torch.cuda.set_device(rank)
    a = torch.randn((1024, 1024), device=f"cuda:{rank}", dtype=torch.bfloat16)
    b = torch.randn_like(a)
    result = torch.empty_like(a)
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream(device=rank)):
        for _ in range(20):
            torch.mm(a, b, out=result)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.mm(a, b, out=result)
    reports = []
    for mode in ("eager", "graph"):
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as profiler:
            for _ in range(20):
                for _ in range(5):
                    if mode == "eager":
                        torch.mm(a, b, out=result)
                    else:
                        graph.replay()
                torch.cuda.synchronize()
        path = output / f"rank-{rank}-{mode}.trace.json"
        profiler.export_chrome_trace(str(path))
        reports.append(inspect_trace(path, rank))
    (output / f"rank-{rank}.json").write_text(json.dumps(reports, indent=2) + "\n")
    print(json.dumps({"rank": rank, "reports": reports}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runtime = {
        "torch": torch.__version__,
        "torch_git": torch.version.git_version,
        "hip": torch.version.hip,
        "kineto_available": torch.profiler.kineto_available(),
        "supported_activities": sorted(str(activity) for activity in torch.profiler.supported_activities()),
        "devices": torch.cuda.device_count(),
        "build": torch.__config__.show(),
    }
    # Reproduce the parent initialization preceding vLLM's spawned workers.
    # https://github.com/pytorch/pytorch/issues/182373
    torch.cuda.init()
    runtime["parent_environment_after_init"] = profiler_environment()
    (args.output / "torch-runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")
    print(json.dumps(runtime), flush=True)
    if runtime["devices"] != 8:
        raise RuntimeError("Require eight visible GPUs for this profiler probe")
    mp.spawn(worker, args=(str(args.output),), nprocs=8, join=True)
    reports = [record for rank in range(8) for record in json.loads((args.output / f"rank-{rank}.json").read_text())]
    passed = all(record["passed"] for record in reports)
    (args.output / "probe-validation.json").write_text(
        json.dumps({"passed": passed, "reports": reports}, indent=2) + "\n"
    )
    if not passed:
        raise RuntimeError("Native profiler GPU coverage failed; inspect the retained traces and runtime report")


if __name__ == "__main__":
    main()
