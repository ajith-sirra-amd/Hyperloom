# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Verify that leftover-worker cleanup never signals a different cgroup."""

import importlib.util
from pathlib import Path
import signal
from unittest.mock import patch

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "examples/kimi-sa/kill-container-processes.py"
SPEC = importlib.util.spec_from_file_location("kimi_container_processes", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
CONTAINER_ID = "a" * 64


def test_only_exact_container_cgroup_is_signalled(tmp_path):
    """Unrelated and similar cgroup names must remain untouched."""
    groups = {
        "101": f"/system.slice/docker-{CONTAINER_ID}.scope",
        "102": f"/system.slice/docker-{'b' * 64}.scope",
        "103": f"/system.slice/docker-{CONTAINER_ID}.scope-unrelated",
        "104": "/system.slice/runner.service",
    }
    for pid, group in groups.items():
        process = tmp_path / pid
        process.mkdir()
        (process / "cgroup").write_text(f"0::{group}\n")
    with (
        patch.object(MODULE.os, "pidfd_open", return_value=99) as pidfd_open,
        patch.object(MODULE.signal, "pidfd_send_signal") as send,
        patch.object(MODULE.os, "close") as close,
    ):
        MODULE.kill_container_processes(CONTAINER_ID, tmp_path)
        pidfd_open.assert_called_once_with(101)
        send.assert_called_once_with(99, signal.SIGKILL)
        close.assert_called_once_with(99)


def test_invalid_container_id_cannot_signal_processes(tmp_path):
    with patch.object(MODULE.signal, "pidfd_send_signal") as send:
        with pytest.raises(ValueError, match="full Docker"):
            MODULE.kill_container_processes("short-id", tmp_path)
        send.assert_not_called()
