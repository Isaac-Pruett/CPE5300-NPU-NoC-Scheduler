"""Checks for the rough singleton embedded-CV workload and runner wiring."""

import contextlib
import io
import unittest
from unittest.mock import patch

from astra.run import apply_schedule, main
from schedulers.discovery import discover_schedulers
from speculative.event_model import EventTrace, EventType
from workloads.embedded_cv import build_embedded_cv
from workloads.single_processor import MAX_ARRIVAL_US


class EmbeddedCVTests(unittest.TestCase):
    def test_defaults_and_round_trip(self):
        trace = build_embedded_cv()
        self.assertEqual(trace.num_ranks, 1)
        self.assertEqual(len(trace.events), 90)
        self.assertEqual(trace.parameters["frame_compute_us"], 25000)
        self.assertIn("not_measured", trace.parameters["timing_source"])
        for index, event in enumerate(trace.events):
            self.assertIs(event.event_type, EventType.COMPUTE)
            self.assertEqual(event.rank, 0)
            self.assertIsNone(event.phase)
            self.assertEqual(event.arrival_us, (index // 3) * 33333)
            self.assertEqual(event.dependencies, [index - 1] if index else [])
            self.assertEqual(event.duration_us, (2000, 20000, 3000)[index % 3])
        self.assertEqual(
            EventTrace.from_dict(trace.to_dict()).to_dict(), trace.to_dict()
        )

    def test_overrides_back_to_back_and_policy_preserve_order(self):
        trace = build_embedded_cv(2, 0, 11, 13, 17)
        self.assertEqual(
            [event.duration_us for event in trace.events], [11, 13, 17] * 2
        )
        self.assertTrue(all(event.arrival_us == 0 for event in trace.events))
        for name in ("fifo", "sjf"):
            scheduled = apply_schedule(trace, discover_schedulers()[name])
            self.assertEqual(
                scheduled.parameters["compute_schedule"]["0"], list(range(6))
            )

    def test_invalid_parameters(self):
        for options in (
            {"frames": 0},
            {"frames": True},
            {"frames": 1.5},
            {"frame_interval_us": -1},
            {"frame_interval_us": True},
            {"frames": 3, "frame_interval_us": MAX_ARRIVAL_US},
            {"preprocess_us": 0},
            {"inference_us": -1},
            {"postprocess_us": 1.5},
            {"inference_us": MAX_ARRIVAL_US + 1},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                build_embedded_cv(**options)

    def test_runner_builds_overrides_with_singleton_config(self):
        with (
            patch(
                "sys.argv",
                [
                    "astra.run",
                    "--workload",
                    "embedded-cv",
                    "--config-dir",
                    "jetson_orin_nano",
                    "--policy",
                    "none",
                    "--cv-frames",
                    "2",
                    "--cv-inference-us",
                    "12345",
                ],
            ),
            patch("astra.run.build_embedded_cv", wraps=build_embedded_cv) as build,
            patch("astra.run.shutil.which", return_value=None),
            contextlib.redirect_stderr(io.StringIO()) as error,
            self.assertRaises(SystemExit),
        ):
            main()
        build.assert_called_once_with(frames=2, inference_us=12345)
        self.assertIn("ASTRA-sim binary missing", error.getvalue())

    def test_runner_rejects_wrong_config_and_misused_options(self):
        for options, message in (
            (["--workload", "embedded-cv"], "workload requires 1"),
            (["--workload", "embedded-cv", "--cv-frames", "0"], "positive integer"),
            (
                ["--workload", "policy-demo", "--cv-frames", "1"],
                "require --workload embedded-cv",
            ),
        ):
            with (
                self.subTest(options=options),
                patch("sys.argv", ["astra.run", *options]),
                patch(
                    "astra.run.shutil.which",
                    side_effect=AssertionError("unexpected binary lookup"),
                ),
                contextlib.redirect_stderr(io.StringIO()) as error,
                self.assertRaises(SystemExit),
            ):
                main()
            self.assertIn(message, error.getvalue())
