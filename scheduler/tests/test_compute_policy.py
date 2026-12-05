"""Unit tests and revision-gated tests of the real embedded ASTRA compute hook.

Run in a rebuilt image with: python -m unittest discover -s tests
-p test_compute_policy.py -v. Integration tests deliberately skip older images.
They invoke ASTRA directly, without offline schedule edges or runner planning.
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from astra.compute_policy import create_selector
from schedulers.fifo import Fifo
from schedulers.task import Task
from speculative.event_model import Event, EventTrace, EventType

MARKER = "runtime-compute-policy-v1"
REVISION = Path("/opt/astra-sim-revision")
RUNTIME_AVAILABLE = REVISION.is_file() and MARKER in REVISION.read_text()
BINARIES = {
    "congestion-aware": "AstraSim_Analytical_Congestion_Aware",
    "congestion-unaware": "AstraSim_Analytical_Congestion_Unaware",
}


def compute(event_id, duration, *, rank=0, **kwargs):
    return Event(
        event_id,
        EventType.COMPUTE,
        rank,
        f"compute_{event_id}",
        duration_us=duration,
        **kwargs,
    )


class ComputePolicyTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "events.json"
        self.trace = EventTrace(
            2,
            [
                compute(10, 1000, phase="prefill"),
                compute(20, 100, phase="prefill"),
                compute(30, 10, phase="decode", arrival_us=200),
                compute(40, 1, rank=1),
                Event(50, EventType.SEND, 1, "send", src=1, dst=0, bytes=16, tag="x"),
                Event(60, EventType.RECV, 0, "recv", src=1, dst=0, bytes=16, tag="x"),
            ],
        )
        self.trace.write_json(self.path)

    def test_policies_select_event_ids_not_indices(self):
        for policy, expected in (
            ("fifo", 20),
            ("sjf", 30),
            ("ljf", 10),
            ("app-layer-criticality", 30),
        ):
            with self.subTest(policy=policy):
                selector = create_selector(policy, self.path, 0)
                self.assertEqual(selector.choose([20, 10, 30]), expected)

    def test_only_snapshot_is_admitted_and_policy_is_recreated(self):
        instances = []

        class Observed(Fifo):
            def __init__(self):
                super().__init__()
                instances.append(self)

        with patch(
            "astra.selector.discover_schedulers",
            return_value={"observed": Observed},
        ):
            selector = create_selector("observed", self.path, 0)
        self.assertEqual(selector.choose([10]), 10)
        self.assertEqual(selector.choose([30, 20]), 30)
        self.assertEqual(len(instances), 2)
        self.assertEqual([task.event.event_id for task in instances[1].queue], [20])
        self.assertTrue(
            all(
                not task.finished and not task.preemptible
                for instance in instances
                for task in instance.queue
            )
        )
        # The adapter does not second-guess readiness from static dependencies or
        # arrival times: the live C++ hook is the sole authority on readiness.
        self.assertEqual(selector.choose([30]), 30)

    def test_ties_preserve_supplied_readiness_order(self):
        self.trace.events[1].duration_us = 10
        self.trace.write_json(self.path)
        self.assertEqual(create_selector("sjf", self.path, 0).choose([30, 20]), 30)

    def test_snapshot_tasks_cannot_mutate_original_metadata(self):
        class Mutating(Fifo):
            def next(self):
                selected = super().next()
                selected.event.phase = "decode"
                selected.event.dependencies.append(999)
                return selected

        with patch(
            "astra.selector.discover_schedulers",
            return_value={"mutating": Mutating},
        ):
            selector = create_selector("mutating", self.path, 0)
        selector.choose([10])
        self.assertEqual(selector.events[10].phase, "prefill")
        self.assertEqual(selector.events[10].dependencies, [])
        self.assertEqual(
            EventTrace.read_json(self.path).to_dict(), self.trace.to_dict()
        )

    def test_reject_unknown_policy_rank_and_missing_sidecar(self):
        with self.assertRaisesRegex(ValueError, "unknown runtime compute policy"):
            create_selector("not-a-policy", self.path, 0)
        with self.assertRaisesRegex(ValueError, "rank"):
            create_selector("fifo", self.path, 2)
        with self.assertRaises(FileNotFoundError):
            create_selector("fifo", self.path.with_name("missing.json"), 0)

    def test_reject_empty_duplicate_foreign_communication_and_unknown_candidates(self):
        selector = create_selector("sjf", self.path, 0)
        for candidates in ([], [10, 10], [40], [60], [999], [True], [10.0]):
            with self.subTest(candidates=candidates), self.assertRaises(ValueError):
                selector.choose(candidates)

    def test_bad_policy_return_values_fail_without_fallback(self):
        for result in (None, 10, Task(self.trace.events[0]), "index-zero"):

            class Broken(Fifo):
                def next(self):
                    return result

            with patch(
                "astra.selector.discover_schedulers",
                return_value={"broken": Broken},
            ):
                selector = create_selector("broken", self.path, 0)
            with (
                self.subTest(result=result),
                self.assertRaisesRegex(ValueError, "admitted candidate"),
            ):
                selector.choose([10])

    def test_preemption_and_changed_ids_fail(self):
        for attribute, value in (
            ("preemptible", True),
            ("finished", True),
            ("event_id", 20),
        ):

            class Broken(Fifo):
                def next(self):
                    selected = super().next()
                    setattr(
                        selected.event if attribute == "event_id" else selected,
                        attribute,
                        value,
                    )
                    return selected

            with patch(
                "astra.selector.discover_schedulers",
                return_value={"broken": Broken},
            ):
                selector = create_selector("broken", self.path, 0)
            with self.subTest(attribute=attribute), self.assertRaises(ValueError):
                selector.choose([10, 20])


@unittest.skipUnless(RUNTIME_AVAILABLE, "rebuild image with runtime-compute-policy-v1")
class ComputePolicySimulationTests(unittest.TestCase):
    def simulate(self, trace, policy, backend, *, overrides=None, success=True):
        from astra.configuration import load_config
        from tracegen.spec_to_chakra import convert_trace

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        original = trace.to_dict()
        trace.write_json(directory / "events.json")
        convert_trace(trace, directory / "workload")
        load_config("jetson_orin_nano", backend=backend).write_to(directory)
        # Use the same one-dimensional FullyConnected fabric at every rank count.
        import yaml

        network_path = directory / "network.yml"
        network = yaml.safe_load(network_path.read_text())
        network["npus_count"] = [trace.num_ranks]
        network_path.write_text(yaml.safe_dump(network))
        load_config(directory, num_ranks=trace.num_ranks, backend=backend)
        environment = dict(os.environ)
        # Isolate these tests from a caller's independent network policy setup.
        for key in tuple(environment):
            if key.startswith("ASTRA_"):
                environment.pop(key)
        environment.update(
            {
                "ASTRA_SCHEDULER_PATH": str(Path(__file__).resolve().parents[1]),
                "ASTRA_COMPUTE_POLICY": policy,
                "ASTRA_POLICY_EVENTS": str(directory / "events.json"),
                "ASTRA_EVENT_TIMING_DIR": str(directory),
            }
        )
        if overrides:
            environment.update(overrides)
        binary = shutil.which(BINARIES[backend])
        self.assertIsNotNone(
            binary, f"marker present but binary missing: {BINARIES[backend]}"
        )
        result = subprocess.run(
            [
                binary,
                f"--workload-configuration={directory / 'workload'}",
                f"--system-configuration={directory / 'system.json'}",
                f"--network-configuration={directory / 'network.yml'}",
                f"--remote-memory-configuration={directory / 'remote_memory.json'}",
            ],
            cwd=directory,
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if not success:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            return result
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            trace.to_dict(),
            original,
            "runtime selection must not insert schedule edges",
        )
        rows = {}
        for rank in range(trace.num_ranks):
            for line in (
                (directory / f"event_timing.rank{rank}.log").read_text().splitlines()
            ):
                prefix, recorded_rank, event_id, stage, tick, period = line.split(",")
                self.assertEqual(prefix, "ASTRA_EVENT_TIMING_V1")
                self.assertEqual(int(recorded_rank), rank)
                row = rows.setdefault(int(event_id), {})
                self.assertNotIn(
                    stage, row, f"duplicate lifecycle stage for {event_id}"
                )
                row[stage] = int(tick) * int(period) / 1000
        self.assertEqual(set(rows), {event.event_id for event in trace.events})
        for event in trace.events:
            row = rows[event.event_id]
            self.assertEqual(set(row), {"ready", "start", "end"})
            self.assertGreaterEqual(row["ready"], event.arrival_us)
            self.assertGreaterEqual(row["start"], row["ready"])
            self.assertGreaterEqual(row["end"], row["start"])
            for dependency in event.dependencies:
                self.assertGreaterEqual(row["ready"], rows[dependency]["end"])
            if event.event_type is EventType.COMPUTE:
                self.assertAlmostEqual(
                    row["end"] - row["start"], max(0.001, event.duration_us)
                )
        for rank in range(trace.num_ranks):
            compute_rows = sorted(
                (
                    rows[event.event_id]
                    for event in trace.events
                    if event.rank == rank and event.event_type is EventType.COMPUTE
                ),
                key=lambda row: row["start"],
            )
            for previous, current in zip(compute_rows, compute_rows[1:]):
                self.assertGreaterEqual(current["start"], previous["end"])
        return rows

    def test_arrivals_and_nonpreemption_on_both_backends(self):
        trace = EventTrace(
            1,
            [
                compute(10, 1000, phase="prefill"),
                compute(20, 100, arrival_us=100, phase="prefill"),
                compute(30, 10, arrival_us=200, phase="decode"),
            ],
        )
        for backend in BINARIES:
            for policy in ("none", "fifo", "sjf", "ljf", "app-layer-criticality"):
                with self.subTest(backend=backend, policy=policy):
                    rows = self.simulate(trace, policy, backend)
                    expected = (
                        [10, 30, 20]
                        if policy in {"sjf", "app-layer-criticality"}
                        else [10, 20, 30]
                    )
                    self.assertEqual(
                        sorted(rows, key=lambda i: rows[i]["start"]), expected
                    )
                    self.assertEqual(rows[10]["end"], 1000)
                    self.assertEqual(rows[20]["ready"], 100)
                    self.assertEqual(rows[30]["ready"], 200)

    def test_initial_idle_and_future_release_do_not_become_fake_compute(self):
        trace = EventTrace(
            1,
            [
                compute(10, 1000, arrival_us=500),
                compute(20, 100, arrival_us=2000),
                compute(30, 10, arrival_us=2000),
            ],
        )
        for backend in BINARIES:
            with self.subTest(backend=backend):
                rows = self.simulate(trace, "sjf", backend)
                self.assertEqual(rows[10]["start"], 500)
                self.assertEqual(rows[30]["start"], 2000)
                self.assertEqual(rows[20]["end"], 2110)

    def test_fifo_uses_observed_readiness_not_event_id(self):
        trace = EventTrace(
            1,
            [
                compute(10, 1000),
                compute(20, 10, arrival_us=200),
                compute(30, 10, arrival_us=100),
            ],
        )
        for backend in BINARIES:
            with self.subTest(backend=backend):
                rows = self.simulate(trace, "fifo", backend)
                self.assertLess(rows[30]["start"], rows[20]["start"])

    def test_actual_network_completion_changes_compute_candidates(self):
        # The short/decode job is eligible only AFTER the real RECV callback.
        # Changing message size changes the live choice, without planning edges.
        for backend in BINARIES:
            for size, short_first in ((256, True), (1_000_000_000, False)):
                trace = EventTrace(
                    2,
                    [
                        compute(10, 1000, phase="prefill"),
                        compute(20, 100, arrival_us=100, phase="prefill"),
                        compute(
                            30, 10, dependencies=[60], arrival_us=200, phase="decode"
                        ),
                        compute(40, 50, rank=1, arrival_us=250),
                        Event(
                            50,
                            EventType.SEND,
                            1,
                            "send",
                            dependencies=[40],
                            src=1,
                            dst=0,
                            bytes=size,
                            tag="network",
                        ),
                        Event(
                            60,
                            EventType.RECV,
                            0,
                            "recv",
                            src=1,
                            dst=0,
                            bytes=size,
                            tag="network",
                        ),
                    ],
                )
                for policy in ("sjf", "app-layer-criticality"):
                    with self.subTest(backend=backend, bytes=size, policy=policy):
                        rows = self.simulate(trace, policy, backend)
                        self.assertEqual(rows[30]["ready"], rows[60]["end"])
                        self.assertEqual(
                            rows[30]["start"] < rows[20]["start"], short_first
                        )
                        self.assertEqual(
                            rows[60]["start"],
                            0,
                            "RECV issuance must not wait for compute",
                        )

    def test_prefill_decode_many_runs_with_releases_and_network_dependencies(self):
        from workloads.prefill_decode_many import build_prefill_decode_many

        trace = build_prefill_decode_many(
            requests_num=3, decode_tokens=2, request_interval_us=100
        )
        for backend in BINARIES:
            for policy in ("fifo", "sjf", "app-layer-criticality"):
                with self.subTest(backend=backend, policy=policy):
                    self.simulate(trace, policy, backend)

    def test_embedding_errors_are_explicit_not_a_silent_fifo_fallback(self):
        trace = EventTrace(1, [compute(10, 1)])
        for backend in BINARIES:
            for policy, overrides, error in (
                ("unknown-policy", {}, "unknown runtime compute policy"),
                (
                    "sjf",
                    {"ASTRA_POLICY_EVENTS": "/missing/events.json"},
                    "FileNotFoundError",
                ),
                ("sjf", {"ASTRA_SCHEDULER_PATH": ""}, "requires ASTRA_SCHEDULER_PATH"),
            ):
                with self.subTest(backend=backend, policy=policy, error=error):
                    result = self.simulate(
                        trace, policy, backend, overrides=overrides, success=False
                    )
                    self.assertIn(error, result.stdout + result.stderr)

    def test_c_api_rejects_malformed_or_nonready_results_and_python_exceptions(self):
        trace = EventTrace(1, [compute(10, 1)])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = root / "astra"
            package.mkdir()
            (package / "__init__.py").write_text("")
            module = package / "compute_policy.py"
            for body, error in (
                ("return 0", "not an actual-ready candidate"),
                ("return True", "must return an integer event ID"),
                ("return None", "must return an integer event ID"),
                ("return -1", "invalid selected event ID"),
                ("return 2**80", "invalid selected event ID"),
                (
                    "raise RuntimeError('deliberate choose failure')",
                    "deliberate choose failure",
                ),
            ):
                module.write_text(
                    "class Selector:\n"
                    "    def choose(self, candidate_ids):\n"
                    f"        {body}\n"
                    "def create_selector(policy_name, events_path, rank):\n"
                    "    return Selector()\n"
                )
                for backend in BINARIES:
                    with self.subTest(backend=backend, body=body):
                        result = self.simulate(
                            trace,
                            "sjf",
                            backend,
                            overrides={
                                "ASTRA_SCHEDULER_PATH": str(root),
                                "PYTHONDONTWRITEBYTECODE": "1",
                            },
                            success=False,
                        )
                        self.assertIn(error, result.stdout + result.stderr)

    def test_none_does_not_require_python_paths_or_sidecar(self):
        trace = EventTrace(1, [compute(10, 1)])
        for backend in BINARIES:
            with self.subTest(backend=backend):
                self.simulate(
                    trace,
                    "none",
                    backend,
                    overrides={
                        "ASTRA_POLICY_EVENTS": "/missing/events.json",
                        "ASTRA_SCHEDULER_PATH": "",
                    },
                )


if __name__ == "__main__":
    unittest.main()
