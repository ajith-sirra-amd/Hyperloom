# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Capture native vLLM worker traces during the AA client's measured phase."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import urllib.request


def request(path, body=None, timeout=30):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:8000" + path, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read().decode()


def generated_tokens():
    values = re.findall(
        r"^vllm:generation_tokens_total(?:\{[^\n]*\})?\s+([\d.eE+-]+)", request("/metrics"), re.MULTILINE
    )
    if not values:
        raise ValueError("The server did not export its generation counter")
    return sum(map(float, values))


def wait_until(client, deadline):
    while time.monotonic() < deadline:
        if client.poll() is not None:
            raise RuntimeError("Measured client ended before the capture completed")
        time.sleep(min(1, max(0, deadline - time.monotonic())))


def measured_start(client, log):
    deadline = time.monotonic() + 1500
    pattern = r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+).*Phase profiling \(profiling\) started"
    while time.monotonic() < deadline:
        if log.exists():
            match = re.search(pattern, log.read_text(errors="replace"), re.MULTILINE)
            if match:
                return datetime.fromisoformat(match[1]).replace(tzinfo=timezone.utc).timestamp()
        wait_until(client, time.monotonic() + 1)
    raise TimeoutError("AA measured phase did not start within 25 minutes")


def capture(client, results, delay, seconds):
    control = {"status": "waiting_for_measurement", "delay_seconds": delay, "capture_seconds": seconds}
    path = results / "profile-control.json"

    def save(status):
        control.update(status=status, updated_unix=time.time())
        path.write_text(json.dumps(control, indent=2) + "\n")
        print("GPU_PROFILE " + json.dumps(control), flush=True)

    attempted = False
    save("waiting_for_measurement")
    try:
        start = measured_start(client, results / "measured/logs/aiperf.log")
        control["measurement_start_unix"] = start
        remaining = start + delay - time.time()
        if remaining <= 0:
            raise RuntimeError("Measured marker arrived after the requested capture target")
        before = generated_tokens()
        save("waiting_for_capture_target")
        wait_until(client, time.monotonic() + remaining)
        progress = generated_tokens() - before
        if progress <= 0:
            raise RuntimeError("No generated-token progress during the settling interval")
        control["generation_tokens_during_settle"] = progress
        request("/health")
        attempted = True
        control["start_requested_unix"] = time.time()
        save("starting_capture")
        request("/start_profile", {"profile_prefix": "kimi-c64-mns128"}, timeout=1200)
        control["start_returned_unix"] = time.time()
        save("capturing")
        wait_until(client, time.monotonic() + seconds)
    except BaseException as exc:
        control["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        try:
            if attempted:
                control["stop_requested_unix"] = time.time()
                save("exporting")
                request("/stop_profile", {}, timeout=1200)
                control["stop_returned_unix"] = time.time()
        except BaseException as exc:
            control["export_error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            save("failed" if "error" in control or "export_error" in control else "exported")


def stop_client(client):
    if client.poll() is None:
        os.killpg(client.pid, signal.SIGTERM)
        try:
            client.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(client.pid, signal.SIGKILL)
            client.wait()


def interrupted(signum, _frame):
    signal.signal(signum, signal.SIG_IGN)
    raise InterruptedError(f"Profile controller received signal {signum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--delay", type=int, default=120)
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.delay <= 0 or not 1 <= args.seconds <= 180:
        parser.error("Require a client command, positive delay and capture duration between 1 and 180 seconds")
    if (args.results / "profile-control.json").exists():
        parser.error("Refusing to reuse an existing profile capture")
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupted)
    client = subprocess.Popen(command, start_new_session=True)
    try:
        capture(client, args.results, args.delay, args.seconds)
        result = client.wait(timeout=7200)
        if result:
            raise RuntimeError(f"Measured client exited with code {result}")
    finally:
        stop_client(client)


if __name__ == "__main__":
    main()
