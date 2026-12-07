"""Regression checks for TP4 ring dependencies and fixed study parameters."""

import contextlib
import csv
import inspect
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from astra.run import BINARIES, main
from speculative.event_model import EventTrace, EventType
from workloads.disaggregated_prefill_decode import (
    build_development_trace,
    build_disaggregated_4p4d,
)
from workloads.roofline import ChipProfile


class RooflineComputeTests(unittest.TestCase):
    def _profile(self):
        return ChipProfile(
            name="test",
            peak_flops_per_s=1.0e15,
            hbm_bytes_per_s=3.35e12,
            mfu=0.5,
            hbm_eff=0.75,
        )

    def test_roofline_sets_compute_model_and_phase_bounds(self):
        trace = build_disaggregated_4p4d(chip_profile=self._profile())
        trace.validate()
        self.assertEqual(trace.parameters["compute_model"], "roofline")
        roofline = trace.parameters["roofline"]
        # Prefill processes all prompt tokens: compute-bound.
        self.assertEqual(roofline["prefill_bound"], "compute")
        # Decode processes one token but re-reads the KV cache: memory-bound.
        self.assertEqual(roofline["decode_bound"], "memory")
        self.assertGreater(trace.parameters["prefill_layer_compute_us"], 0)
        self.assertGreater(trace.parameters["decode_layer_compute_us"], 0)

    def test_explicit_and_profile_are_mutually_exclusive(self):
        with self.assertRaises(ValueError):
            build_disaggregated_4p4d(
                prefill_layer_compute_us=5,
                decode_layer_compute_us=2,
                chip_profile=self._profile(),
            )

    def test_missing_both_compute_sources_fails(self):
        with self.assertRaises(ValueError):
            build_disaggregated_4p4d()


class DisaggregatedPrefillDecodeTests(unittest.TestCase):
    def test_ring_operations_share_previous_step_dependencies(self):
        trace = build_disaggregated_4p4d(
            num_layers=2,
            batch_size=1,
            prompt_len=16,
            decode_passes=2,
            prefill_layer_compute_us=10,
            decode_layer_compute_us=2,
        )
        by_name = {event.name: event for event in trace.events}
        phases = [("prefill", range(4))] + [
            (f"dec{step}", range(4, 8)) for step in (1, 2)
        ]
        for phase, ranks in phases:
            for layer in range(2):
                previous = {}
                for operation in ("attn", "mlp"):
                    compute = {
                        rank: next(
                            event
                            for event in trace.events
                            if event.name == f"{phase}_L{layer}_{operation}_compute"
                            and event.rank == rank
                        )
                        for rank in ranks
                    }
                    if operation == "mlp":
                        for rank in ranks:
                            self.assertEqual(
                                set(compute[rank].dependencies), previous[rank]
                            )
                    previous = {
                        rank: {event.event_id} for rank, event in compute.items()
                    }
                    for step in range(6):
                        prefix = f"{phase}_L{layer}_{operation}_ring{step}_"
                        events = [
                            event
                            for event in trace.events
                            if event.name.startswith(prefix)
                        ]
                        self.assertEqual(len(events), 8)
                        completed = {}
                        for rank in ranks:
                            local = [event for event in events if event.rank == rank]
                            self.assertEqual(len(local), 2)
                            self.assertEqual(
                                {event.event_type for event in local},
                                {EventType.SEND, EventType.RECV},
                            )
                            for event in local:
                                with self.subTest(event=event.name):
                                    self.assertEqual(
                                        set(event.dependencies), previous[rank]
                                    )
                            completed[rank] = {event.event_id for event in local}
                        previous = completed
                if layer == 0:
                    for rank in ranks:
                        next_compute = next(
                            event
                            for event in trace.events
                            if event.name == f"{phase}_L1_attn_compute"
                            and event.rank == rank
                        )
                        self.assertEqual(set(next_compute.dependencies), previous[rank])
                elif phase == "prefill":
                    for rank in ranks:
                        send = by_name[f"kv_xfer_{rank}_{rank + 4}_s"]
                        self.assertEqual(set(send.dependencies), previous[rank])
                else:
                    token_send = by_name[f"{phase}_tok_4_5_s"]
                    self.assertEqual(set(token_send.dependencies), previous[4])
        trace.validate()
        self.assertEqual(
            EventTrace.from_dict(trace.to_dict()).to_dict(), trace.to_dict()
        )

    def test_study_defaults_and_output_token_convention(self):
        defaults = inspect.signature(build_disaggregated_4p4d).parameters
        self.assertEqual(defaults["num_layers"].default, 80)
        self.assertEqual(defaults["batch_size"].default, 4)
        self.assertEqual(defaults["prompt_len"].default, 1024)
        self.assertEqual(defaults["decode_passes"].default, 15)
        # One layer exercises all default decode passes without a full study trace.
        trace = build_disaggregated_4p4d(
            num_layers=1,
            prefill_layer_compute_us=10,
            decode_layer_compute_us=2,
        )
        self.assertEqual(trace.parameters["decode_passes"], 15)
        self.assertEqual(trace.parameters["total_output_tokens"], 16)
        decode = [
            event
            for event in trace.events
            if event.event_type is EventType.COMPUTE and event.phase == "decode"
        ]
        self.assertEqual(len(decode), 15 * 4 * 2)
        self.assertTrue(any(event.name == "dec15_L0_attn_compute" for event in decode))
        self.assertFalse(any(event.name.startswith("dec16_") for event in decode))
        self.assertEqual(trace.parameters["kv_bytes_per_rank"] * 80, 335_544_320)

    def test_compute_split_preserves_each_rank_layer_budget(self):
        for prefill_us, decode_us in ((10, 2), (11, 3), (1, 0), (0, 1)):
            with self.subTest(prefill_us=prefill_us, decode_us=decode_us):
                trace = build_disaggregated_4p4d(
                    num_layers=2,
                    batch_size=1,
                    prompt_len=16,
                    decode_passes=2,
                    prefill_layer_compute_us=prefill_us,
                    decode_layer_compute_us=decode_us,
                )
                for phase, ranks, budget in (
                    ("prefill", range(4), prefill_us),
                    ("dec1", range(4, 8), decode_us),
                    ("dec2", range(4, 8), decode_us),
                ):
                    for layer in range(2):
                        for rank in ranks:
                            compute = [
                                event
                                for event in trace.events
                                if event.event_type is EventType.COMPUTE
                                and event.rank == rank
                                and event.name.startswith(f"{phase}_L{layer}_")
                            ]
                            self.assertEqual(len(compute), 2)
                            self.assertEqual(
                                [event.duration_us for event in compute],
                                [budget // 2, budget - budget // 2],
                            )
                parameters = trace.parameters
                self.assertEqual(
                    parameters["compute_split"],
                    "equal_integer_us_attention_floor_mlp_remainder",
                )
                for phase, budget in (("prefill", prefill_us), ("decode", decode_us)):
                    self.assertEqual(parameters[f"{phase}_layer_compute_us"], budget)
                    self.assertEqual(
                        parameters[f"{phase}_attention_compute_us"], budget // 2
                    )
                    self.assertEqual(
                        parameters[f"{phase}_mlp_compute_us"], budget - budget // 2
                    )

    def test_decode_local_readiness_and_collective_group_dependencies(self):
        trace = build_development_trace()
        by_id = {event.event_id: event for event in trace.events}
        sends = {
            event.tag: event.event_id
            for event in trace.events
            if event.event_type is EventType.SEND
        }

        # Include matched communication edges when following cross-rank causality.
        def ancestors(event_id):
            pending = [event_id]
            visited = set()
            while pending:
                current = pending.pop()
                if current in visited:
                    continue
                visited.add(current)
                event = by_id[current]
                pending.extend(event.dependencies)
                if event.event_type is EventType.RECV:
                    pending.append(sends[event.tag])
            return visited

        kv_receives = {
            event.rank: event.event_id
            for event in trace.events
            if event.event_type is EventType.RECV
            and event.tag is not None
            and event.tag.startswith("kv_xfer_")
        }
        attention = {
            event.rank: event
            for event in trace.events
            if event.name == "dec1_L0_attn_compute"
        }
        self.assertEqual(set(attention), set(range(4, 8)))
        for rank, event in attention.items():
            self.assertEqual(event.dependencies, [kv_receives[rank]])
        for event in trace.events:
            if event.name == "dec1_L0_mlp_compute":
                required = ancestors(event.event_id)
                # A late shard may delay its local attention, but no MLP can
                # bypass that rank's contribution to the attention collective.
                self.assertTrue(set(kv_receives.values()) <= required)
                self.assertTrue(
                    {item.event_id for item in attention.values()} <= required
                )

    def test_development_case_keeps_one_incremental_decode_pass(self):
        trace = build_development_trace()
        self.assertEqual(trace.parameters["decode_passes"], 1)
        self.assertEqual(trace.parameters["total_output_tokens"], 2)
        kv_sends = [
            event
            for event in trace.events
            if event.event_type is EventType.SEND
            and event.tag is not None
            and event.tag.startswith("kv_xfer_")
        ]
        self.assertEqual(len(kv_sends), 4)
        self.assertEqual([event.bytes for event in kv_sends], [16_384] * 4)
        self.assertEqual(
            sum(event.bytes for event in kv_sends if event.bytes is not None), 65_536
        )


class DisaggregatedRunnerTests(unittest.TestCase):
    def test_invalid_arguments_fail_before_starting_simulation(self):
        base = [
            "astra.run",
            "--workload",
            "disaggregated-prefill-decode",
            "--config-dir",
            "generic_8rank",
            "--policy",
            "none",
        ]
        cases = (
            ([], "Explicit prefill_layer_compute_us"),
            (
                ["--development-case", "--prefill-layer-compute-us", "-1"],
                "non-negative",
            ),
            (["--development-case", "--policy", "fifo"], "requires --policy none"),
            (["--development-case", "--config-dir", "two_rank"], "workload requires 8"),
            (
                ["--workload", "policy-demo", "--development-case"],
                "require disaggregated",
            ),
            (
                ["--workload", "policy-demo", "--decode-layer-compute-us", "2"],
                "require disaggregated",
            ),
        )
        for options, message in cases:
            with self.subTest(options=options):
                error = io.StringIO()
                with (
                    patch("sys.argv", base + options),
                    patch(
                        "astra.run.shutil.which",
                        side_effect=AssertionError("must not locate binary"),
                    ),
                    contextlib.redirect_stderr(error),
                    self.assertRaises(SystemExit) as raised,
                ):
                    main()
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(message, error.getvalue())

    def test_development_compute_overrides_are_passed_to_generator(self):
        from workloads.disaggregated_prefill_decode import build_disaggregated_4p4d

        error = io.StringIO()
        with (
            patch(
                "sys.argv",
                [
                    "astra.run",
                    "--workload",
                    "disaggregated-prefill-decode",
                    "--development-case",
                    "--config-dir",
                    "generic_8rank",
                    "--policy",
                    "none",
                    "--prefill-layer-compute-us",
                    "0",
                    "--decode-layer-compute-us",
                    "3",
                ],
            ),
            patch(
                "astra.run.build_disaggregated_4p4d", wraps=build_disaggregated_4p4d
            ) as build,
            patch("astra.run.shutil.which", return_value=None),
            contextlib.redirect_stderr(error),
            self.assertRaises(SystemExit),
        ):
            main()
        self.assertIn("ASTRA-sim binary missing", error.getvalue())
        build.assert_called_once_with(
            num_layers=1,
            batch_size=1,
            prompt_len=16,
            decode_passes=1,
            prefill_layer_compute_us=0,
            decode_layer_compute_us=3,
            chip_profile=None,
        )

    @unittest.skipUnless(
        shutil.which(BINARIES["congestion-aware"]), "requires container ASTRA binary"
    )
    def test_tiny_workload_completes_with_valid_observed_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "tiny"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "astra.run",
                    "--workload",
                    "disaggregated-prefill-decode",
                    "--development-case",
                    "--config-dir",
                    "generic_8rank",
                    "--policy",
                    "none",
                    "--output-dir",
                    str(output),
                    "--timeout",
                    "30",
                ],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(set(summary["ranks"]), {str(rank) for rank in range(8)})
            self.assertEqual(summary["parameters"]["workload_case"], "development")
            self.assertEqual(summary["scheduling_policy"], "none")
            trace = EventTrace.read_json(output / "events.json")
            self.assertEqual(len(trace.events), 222)
            self.assertEqual(summary["event_timing"]["event_count"], len(trace.events))
            self.assertEqual(len(list(output.glob("workload.*.et"))), 8)
            for artifact in ("gantt.png", "timesteps.json"):
                self.assertTrue((output / artifact).is_file())
            with (output / "event_timing.csv").open(newline="") as stream:
                rows = {int(row["event_id"]): row for row in csv.DictReader(stream)}
            self.assertEqual(set(rows), {event.event_id for event in trace.events})
            kv_sends = [
                event
                for event in trace.events
                if event.event_type is EventType.SEND
                and event.tag is not None
                and event.tag.startswith("kv_xfer_")
            ]
            self.assertEqual(
                sum(event.bytes for event in kv_sends if event.bytes is not None),
                65_536,
            )
            for event in trace.events:
                for dependency in event.dependencies:
                    self.assertGreaterEqual(
                        int(rows[event.event_id]["start_cycle"]),
                        int(rows[dependency]["end_cycle"]),
                    )
            attention_ends = [
                int(rows[event.event_id]["end_cycle"])
                for event in trace.events
                if event.name == "dec1_L0_attn_compute"
            ]
            for event in trace.events:
                if event.name == "dec1_L0_mlp_compute":
                    self.assertGreaterEqual(
                        int(rows[event.event_id]["start_cycle"]), max(attention_ends)
                    )


if __name__ == "__main__":
    unittest.main()
