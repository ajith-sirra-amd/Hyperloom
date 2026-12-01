# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Worker coverage and lifecycle contracts for the Kimi native profile capture."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch


def load_module(name):
    path = Path(__file__).resolve().parents[2] / "examples/kimi-sa" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


report = load_module("profile_report")
capture = load_module("profile_capture")


class ProfileValidationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "profiles/torch").mkdir(parents=True)
        (self.root / "measured/logs").mkdir(parents=True)
        (self.root / "profile-control.json").write_text(json.dumps({"status": "exported"}))
        (self.root / "measured/profile_export_aiperf.json").write_text(
            json.dumps(
                {
                    "is_complete": True,
                    "was_cancelled": False,
                    "error_summary": [],
                    "request_count": {"avg": 320},
                    "request_error_rate": {"avg": 0},
                }
            )
        )
        (self.root / "measured/logs/aiperf.log").write_text(
            "PhaseRecordsStats(phase=CreditPhase.PROFILING, start_ns=100000000000, sent_end_ns=200000000000)"
        )
        for device in range(8):
            self.write_trace(device)

    def write_trace(self, device, base=100_000_000_000):
        events = [
            {"cat": "kernel", "name": "prefill", "ts": 1_000_000, "dur": 100, "args": {"device": device}},
            {"cat": "kernel", "name": "decode", "ts": 31_000_000, "dur": 200, "args": {"device": device}},
        ]
        (self.root / f"profiles/torch/rank{device}.trace.json").write_text(
            json.dumps({"baseTimeNanoseconds": base, "traceEvents": events})
        )

    def test_all_ranks_and_summed_kernel_time(self):
        result, kernels = report.validate(self.root, 20)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(len(result["workers"]), 8)
        ranking = report.ranked_rows(kernels)
        self.assertEqual(ranking[0]["kernel"], "decode")
        self.assertEqual(ranking[0]["calls"], 8)
        self.assertAlmostEqual(ranking[0]["gpu_time_percent"], 200 / 3)

    def test_missing_rank_fails(self):
        (self.root / "profiles/torch/rank7.trace.json").unlink()
        with self.assertRaisesRegex(ValueError, "eight complete"):
            report.validate(self.root, 20)

    def test_capture_outside_measured_sending_fails(self):
        self.write_trace(7, base=200_000_000_000)
        with self.assertRaisesRegex(ValueError, "outside measured"):
            report.validate(self.root, 20)

    def test_insufficient_common_coverage_fails(self):
        with self.assertRaisesRegex(ValueError, "common GPU extent"):
            report.validate(self.root, 40)

    def test_corrupt_export_fails(self):
        (self.root / "profiles/torch/rank7.trace.json").write_text('{"traceEvents":')
        with self.assertRaises(ValueError):
            report.validate(self.root, 20)

    def test_uncertain_start_still_requests_stop(self):
        client = Mock()
        client.poll.return_value = None

        def request(path, *_args, **_kwargs):
            if path == "/start_profile":
                raise TimeoutError("start acknowledgement lost")
            return ""

        with (
            patch.object(capture, "measured_start", return_value=100),
            patch.object(capture.time, "time", return_value=100),
            patch.object(capture, "generated_tokens", side_effect=[100, 200]),
            patch.object(capture, "wait_until"),
            patch.object(capture, "request", side_effect=request) as http,
        ):
            with self.assertRaises(TimeoutError):
                capture.capture(client, self.root, 120, 30)
        self.assertIn("/stop_profile", [call.args[0] for call in http.call_args_list])
        self.assertEqual(json.loads((self.root / "profile-control.json").read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
