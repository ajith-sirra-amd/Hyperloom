# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Check that Kimi cleanup targets only the supplied, validated container."""

import os
from pathlib import Path
import subprocess

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "examples/kimi-sa/stop-container.sh"
CONTAINER_ID = "a" * 64


@pytest.fixture
def cleanup_environment(tmp_path):
    """Replace host commands so the cleanup contract can be checked without Docker."""
    commands = {
        "docker": """#!/bin/bash
if [[ $1 == kill ]]; then
    printf '%s\\n' "$*" >> "$KILL_LOG"
    exit "$KILL_EXIT"
elif [[ $3 == '{{.Name}}' ]]; then
    printf '%s\\n' "$CONTAINER_NAME"
elif [[ $3 == '{{.State.Running}}' ]]; then
    if [[ -f $KILL_LOG ]]; then
        printf '%s\\n' "$STILL_RUNNING"
    else
        printf '%s\\n' "$INITIALLY_RUNNING"
    fi
else
    printf '{}\\n'
fi
""",
        "rocm-smi": "#!/bin/bash\nprintf '{}\\n'\n",
        "sleep": "#!/bin/bash\nexit 0\n",
    }
    for name, source in commands.items():
        command = tmp_path / name
        command.write_text(source)
        command.chmod(0o755)
    return {
        **os.environ,
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "STOP_CONTAINER": CONTAINER_ID,
        "CONTAINER_NAME": "/kimi-sa-server-123",
        "INITIALLY_RUNNING": "true",
        "STILL_RUNNING": "false",
        "KILL_EXIT": "0",
        "KILL_LOG": str(tmp_path / "kill.log"),
    }


@pytest.mark.parametrize(
    ("overrides", "expected_code", "should_kill"),
    [
        ({"STOP_CONTAINER": "short-id"}, 2, False),
        ({"CONTAINER_NAME": "/someone-elses-server"}, 2, False),
        ({}, 0, True),
        ({"STILL_RUNNING": "true"}, 1, True),
        ({"INITIALLY_RUNNING": "false"}, 0, False),
        ({"KILL_EXIT": "1"}, 0, True),
        ({"KILL_EXIT": "1", "STILL_RUNNING": "true"}, 1, True),
    ],
)
def test_cleanup_scope_and_outcome(cleanup_environment, overrides, expected_code, should_kill):
    environment = cleanup_environment | overrides
    result = subprocess.run(["bash", str(SCRIPT)], env=environment, capture_output=True, text=True, check=False)
    assert result.returncode == expected_code, result.stdout + result.stderr
    kill_log = Path(environment["KILL_LOG"])
    if should_kill:
        assert kill_log.read_text() == f"kill --signal KILL {CONTAINER_ID}\n"
    else:
        assert not kill_log.exists()
