# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Verify native profiler configuration and archive the installed serving sources."""

import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile

from vllm.config import ProfilerConfig


def main():
    results = Path(sys.argv[1])
    config = ProfilerConfig(
        profiler="torch",
        torch_profiler_dir="/profiles",
        torch_profiler_activities=["CPU", "CUDA"],
        ignore_frontend=True,
        torch_profiler_with_stack=False,
        torch_profiler_record_shapes=False,
        torch_profiler_with_memory=False,
        torch_profiler_use_gzip=True,
        torch_profiler_dump_cuda_time_total=False,
    )
    manifest = {
        "profiler_config": str(config),
        "profiler_fields": sorted(config.__dataclass_fields__),
        "python": sys.version,
        "packages": {},
    }
    with tarfile.open(results / "served-source.tar.gz", "w:gz") as archive:
        for name in ("vllm", "aiter"):
            spec = importlib.util.find_spec(name)
            if spec is None or spec.origin is None:
                raise RuntimeError(f"Cannot locate serving package {name}")
            root = Path(spec.origin).parent
            package = {"root": str(root), "files": {}}
            git_root = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=False
            )
            if git_root.returncode == 0:
                package["git_root"] = git_root.stdout.strip()
                package["git_head"] = subprocess.check_output(
                    ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
                ).strip()
            try:
                package["version"] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                package["version"] = None
            for path in sorted(root.rglob("*")):
                if not path.is_file() or path.suffix not in {".py", ".cpp", ".cu", ".cuh", ".h", ".hip", ".csv"}:
                    continue
                relative = path.relative_to(root).as_posix()
                package["files"][relative] = hashlib.sha256(path.read_bytes()).hexdigest()
                archive.add(path, arcname=f"{name}/{relative}")
            manifest["packages"][name] = package
    (results / "profile-runtime.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Native profiler configuration validated; installed vLLM/AITER sources archived.", flush=True)


if __name__ == "__main__":
    main()
