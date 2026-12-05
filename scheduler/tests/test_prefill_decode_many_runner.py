"""Many-request runner dispatch and validation without executing ASTRA."""

import contextlib
import io
import unittest
from unittest.mock import patch

from astra import run
from workloads.prefill_decode_many import build_prefill_decode_many


class PrefillDecodeManyRunnerTests(unittest.TestCase):
    shared_defaults = {
        "decode_tokens": 4,
        "prefill_compute_us": 1000,
        "decode_compute_us": 100,
        "prefill_bytes": 1048576,
        "decode_bytes": 4096,
    }

    def invoke(self, options):
        traces = []

        def generate(**kwargs):
            trace = build_prefill_decode_many(**kwargs)
            traces.append(trace)
            return trace

        error = io.StringIO()
        with (
            patch(
                "sys.argv",
                [
                    "astra.run",
                    "--workload",
                    "prefill-decode-many",
                    "--config-dir",
                    "generic_8rank",
                    "--policy",
                    "none",
                    *options,
                ],
            ),
            patch.object(
                run, "build_prefill_decode_many", side_effect=generate
            ) as build,
            patch.object(
                run,
                "apply_schedule",
                side_effect=AssertionError("must preserve chains"),
            ),
            patch.object(run.shutil, "which", return_value=None) as which,
            contextlib.redirect_stderr(error),
            self.assertRaises(SystemExit) as raised,
        ):
            run.main()
        self.assertEqual(raised.exception.code, 2)
        self.assertNotIn("Traceback", error.getvalue())
        return error.getvalue(), build, which, traces

    def test_defaults_are_left_to_generator_and_require_four_ranks(self):
        error, build, which, traces = self.invoke([])
        build.assert_called_once_with(**self.shared_defaults)
        self.assertEqual(traces[0].num_ranks, 4)
        self.assertEqual(traces[0].parameters["requests"], 3)
        self.assertEqual(traces[0].parameters["request_interval_us"], 100)
        self.assertIn("workload requires 4", error)
        which.assert_not_called()

    def test_choice_dispatch_and_all_overrides(self):
        error, build, which, traces = self.invoke(
            [
                "--requests-num",
                "7",
                "--request-interval-us",
                "23",
                "--decode-tokens",
                "2",
                "--prefill-compute-us",
                "11",
                "--decode-compute-us",
                "3",
                "--prefill-bytes",
                "2048",
                "--decode-bytes",
                "64",
            ]
        )
        build.assert_called_once_with(
            decode_tokens=2,
            prefill_compute_us=11,
            decode_compute_us=3,
            prefill_bytes=2048,
            decode_bytes=64,
            requests_num=7,
            request_interval_us=23,
        )
        self.assertEqual(traces[0].num_ranks, 8)
        self.assertIn("ASTRA-sim binary missing", error)
        which.assert_called_once()

    def test_omitted_interval_is_not_forwarded(self):
        error, build, which, traces = self.invoke(["--requests-num", "7"])
        build.assert_called_once_with(**self.shared_defaults, requests_num=7)
        self.assertEqual(traces[0].parameters["request_interval_us"], 100)
        self.assertIn("ASTRA-sim binary missing", error)
        which.assert_called_once()

    def test_explicit_zero_interval_is_forwarded_without_request_count(self):
        error, build, which, traces = self.invoke(["--request-interval-us", "0"])
        build.assert_called_once_with(**self.shared_defaults, request_interval_us=0)
        self.assertEqual(traces[0].parameters["requests"], 3)
        self.assertEqual(traces[0].parameters["request_interval_us"], 0)
        self.assertIn("workload requires 4", error)
        which.assert_not_called()

    def test_compute_and_network_policies_can_be_combined_without_offline_edges(self):
        for policy in ("none", "fifo", "sjf", "app-layer-criticality"):
            for network_policy in ("fifo", "sjf", "app-layer-criticality"):
                with self.subTest(policy=policy, network_policy=network_policy):
                    error, build, which, traces = self.invoke(
                        [
                            "--requests-num",
                            "7",
                            "--policy",
                            policy,
                            "--network-policy",
                            network_policy,
                        ]
                    )
                    self.assertIn("ASTRA-sim binary missing", error)
                    build.assert_called_once()
                    which.assert_called_once()
                    self.assertNotIn("compute_schedule", traces[0].parameters)
                    self.assertEqual(traces[0].parameters["scheduling_policy"], policy)
                    self.assertEqual(
                        traces[0].parameters["compute_scheduling_mode"],
                        "native" if policy == "none" else "runtime",
                    )

    def test_non_fifo_network_policy_requires_contention_backend(self):
        error, build, which, _ = self.invoke(
            [
                "--backend",
                "congestion-unaware",
                "--network-policy",
                "sjf",
            ]
        )
        self.assertIn("requires --backend congestion-aware", error)
        build.assert_not_called()
        which.assert_not_called()

    def test_request_options_are_rejected_on_other_workloads(self):
        for workload in ("prefill-decode", "speculative", "policy-demo"):
            for flag, value in (
                ("--requests-num", "7"),
                ("--request-interval-us", "0"),
            ):
                with self.subTest(workload=workload, flag=flag):
                    error, build, which, _ = self.invoke(
                        [
                            "--workload",
                            workload,
                            flag,
                            value,
                        ]
                    )
                    self.assertIn("require --workload prefill-decode-many", error)
                    build.assert_not_called()
                    which.assert_not_called()

    def test_generator_value_errors_become_parser_errors(self):
        for flag, value, message in (
            ("--requests-num", "0", "requests must be positive"),
            ("--requests-num", "-1", "requests must be positive"),
            ("--request-interval-us", "-1", "request_interval_us must be non-negative"),
            ("--decode-tokens", "0", "decode_tokens must be positive"),
            ("--prefill-compute-us", "-1", "compute durations must be non-negative"),
            ("--decode-compute-us", "-1", "compute durations must be non-negative"),
            ("--prefill-bytes", "0", "activation byte counts must be positive"),
            ("--decode-bytes", "0", "activation byte counts must be positive"),
        ):
            with self.subTest(flag=flag, value=value):
                error, build, which, _ = self.invoke([flag, value])
                self.assertIn(message, error)
                build.assert_called_once()
                which.assert_not_called()

    def test_wrong_rank_config_is_rejected_before_binary_lookup(self):
        error, build, which, _ = self.invoke(
            [
                "--requests-num",
                "7",
                "--config-dir",
                "two_rank",
            ]
        )
        build.assert_called_once_with(**self.shared_defaults, requests_num=7)
        self.assertIn("workload requires 8", error)
        which.assert_not_called()


if __name__ == "__main__":
    unittest.main()
