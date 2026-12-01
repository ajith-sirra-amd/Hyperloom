# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Kill surviving processes only in the explicitly selected Docker cgroup."""

import os
from pathlib import Path
import re
import signal


def kill_container_processes(container_id: str, proc_root: Path = Path("/proc")) -> None:
    """Use PID file descriptors to avoid signalling a reused process identifier."""
    if not re.fullmatch(r"[a-f0-9]{64}", container_id):
        raise ValueError("Expected a full Docker container ID")
    target = f"/system.slice/docker-{container_id}.scope"
    for process in proc_root.iterdir():
        if not process.name.isdigit():
            continue
        try:
            groups = [line.split(":", 2)[2] for line in (process / "cgroup").read_text().splitlines()]
            if target not in groups:
                continue
            pid = int(process.name)
            descriptor = os.pidfd_open(pid)
            try:
                groups = [line.split(":", 2)[2] for line in (process / "cgroup").read_text().splitlines()]
                if target in groups:
                    print(f"Sending SIGKILL to PID {pid} in {target}", flush=True)
                    signal.pidfd_send_signal(descriptor, signal.SIGKILL)
            finally:
                os.close(descriptor)
        except (FileNotFoundError, ProcessLookupError):
            continue


if __name__ == "__main__":
    kill_container_processes(os.environ["STOP_CONTAINER"])
