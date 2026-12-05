"""Network bridge unit tests and real-link contention regression tests.

Integration requires /opt/astra-sim-revision markers runtime-network-policy-v1,
astra-transfer-phase-v1, and (for coexistence) runtime-compute-policy-v1.
Run: python -m unittest discover -s tests -p test_network_policy_backend.py -v
The fixtures invoke the binaries directly; no runner or offline schedule edges.
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from astra.network_policy import create_selector
from schedulers.fifo import Fifo
from schedulers.task import Task
from speculative.event_model import Event, EventTrace, EventType

REVISION = Path("/opt/astra-sim-revision")
MARKERS = REVISION.read_text() if REVISION.is_file() else ""
AVAILABLE = all(
    marker in MARKERS
    for marker in (
        "runtime-network-policy-v1",
        "astra-transfer-phase-v1",
    )
)


class NetworkPolicyTests(unittest.TestCase):
    def test_discovered_policies_use_bytes_and_original_phase(self):
        candidates = [(400, "prefill"), (100, "prefill"), (800, "decode")]
        for policy, expected in (
            ("fifo", 0),
            ("sjf", 1),
            ("ljf", 2),
            ("app-layer-criticality", 2),
        ):
            with self.subTest(policy=policy):
                self.assertEqual(create_selector(policy).choose(candidates), expected)
        self.assertEqual(
            candidates, [(400, "prefill"), (100, "prefill"), (800, "decode")]
        )

    def test_fresh_snapshot_tasks_cost_and_deterministic_ties(self):
        instances = []

        class Observed(Fifo):
            def __init__(self):
                super().__init__()
                instances.append(self)

            def admit(self, tasks):
                self.observed = list(tasks)
                super().admit(tasks)

        selector = create_selector("fifo")
        selector.policy_factory = Observed
        candidates = [(7, "decode"), (8, "prefill")]
        self.assertEqual(selector.choose(candidates), 0)
        instances[0].observed[0].event.phase = "prefill"
        self.assertEqual(selector.choose(candidates), 0)
        self.assertEqual(len(instances), 2)
        self.assertIsNot(instances[0].observed[0], instances[1].observed[0])
        task = instances[1].observed[0]
        self.assertIsInstance(task, Task)
        self.assertEqual(task.estimated_cost, 7)
        self.assertEqual(task.event.bytes, 7)
        self.assertEqual(task.event.phase, "decode")
        self.assertFalse(task.preemptible)
        for policy in ("fifo", "sjf", "ljf", "app-layer-criticality"):
            self.assertEqual(create_selector(policy).choose([(7, "decode")] * 3), 0)

    def test_bad_inputs_are_errors(self):
        with self.assertRaises(ValueError):
            create_selector("not-a-policy")
        selector = create_selector("sjf")
        for candidates in (
            [],
            [(0, "")],
            [(-1, "")],
            [(True, "")],
            [(2**64, "")],
            [(1, "invented")],
            [(1,)],
            [None],
        ):
            with self.subTest(candidates=candidates), self.assertRaises(ValueError):
                selector.choose(candidates)

    def test_invalid_policy_results_never_fall_back(self):
        for mode in ("foreign", "index", "bool", "preempt", "finished", "id", "raise"):

            class Broken(Fifo):
                def next(self):
                    task = self.queue[0]
                    if mode == "foreign":
                        return Task(task.event)
                    if mode == "index":
                        return 0
                    if mode == "bool":
                        return False
                    if mode == "raise":
                        raise RuntimeError("intentional network policy error")
                    if mode == "preempt":
                        task.preemptible = True
                    if mode == "finished":
                        task.finished = True
                    if mode == "id":
                        task.event.event_id = 1
                    return task

            selector = create_selector("fifo")
            selector.policy_factory = Broken
            with self.subTest(mode=mode), self.assertRaises((ValueError, RuntimeError)):
                selector.choose([(1, "prefill"), (2, "decode")])


@unittest.skipUnless(
    AVAILABLE, "rebuild with network-policy and transfer-phase markers"
)
class NetworkPolicySimulationTests(unittest.TestCase):
    def simulate(
        self,
        policy,
        *,
        compute="none",
        overrides=None,
        success=True,
        adapter=None,
        backend="Congestion_Aware",
    ):
        import yaml

        from astra.configuration import load_config
        from tracegen.spec_to_chakra import convert_trace

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            events = []
            # Independent sources avoid Astra's one-communication-per-rank gate.
            # The blocker reaches the switch first; the other transfers arrive
            # while its switch->destination link is active. This also exercises
            # phase retention over multiple hops, not just frontend assignment.
            for i, (size, phase) in enumerate(
                (
                    (100_000_000, "prefill"),
                    (4_000_000, "prefill"),
                    (1_000_000, "prefill"),
                    (8_000_000, "decode"),
                )
            ):
                for offset, (rank, kind) in enumerate(
                    ((i, EventType.SEND), (4, EventType.RECV))
                ):
                    events.append(
                        Event(
                            10 + 2 * i + offset,
                            kind,
                            rank,
                            f"transfer-{i}-{rank}",
                            src=i,
                            dst=4,
                            bytes=size,
                            tag=f"transfer-{i}",
                            phase=phase,
                            arrival_us=(110_000 + i * 10_000)
                            if kind is EventType.SEND and i
                            else 0,
                        )
                    )
            # Both hooks execute in the same process, with independent policies.
            events.extend(
                [
                    Event(
                        100,
                        EventType.COMPUTE,
                        0,
                        "active-compute",
                        duration_us=100,
                        phase="prefill",
                    ),
                    Event(
                        101,
                        EventType.COMPUTE,
                        0,
                        "queued-long",
                        duration_us=20,
                        arrival_us=10,
                        phase="prefill",
                    ),
                    Event(
                        102,
                        EventType.COMPUTE,
                        0,
                        "queued-short",
                        duration_us=5,
                        arrival_us=20,
                        phase="decode",
                    ),
                ]
            )
            trace = EventTrace(5, events)
            trace.write_json(directory / "events.json")
            convert_trace(trace, directory / "workload")
            backend_name = (
                "congestion-aware"
                if backend == "Congestion_Aware"
                else "congestion-unaware"
            )
            load_config("jetson_orin_nano", backend=backend_name).write_to(directory)
            network_path = directory / "network.yml"
            network = yaml.safe_load(network_path.read_text())
            network.update(
                topology=["Switch"], npus_count=[5], bandwidth=[1.0], latency=[10.0]
            )
            network_path.write_text(yaml.safe_dump(network))
            environment = {
                key: value
                for key, value in os.environ.items()
                if not key.startswith("ASTRA_")
            }
            environment.update(
                ASTRA_SCHEDULER_PATH=str(Path(__file__).resolve().parents[1]),
                ASTRA_COMPUTE_POLICY=compute,
                ASTRA_POLICY_EVENTS=str(directory / "events.json"),
                ASTRA_EVENT_TIMING_DIR=str(directory),
            )
            if policy is not None:
                environment["ASTRA_NETWORK_POLICY"] = policy
            if adapter is not None:
                package = directory / "astra"
                package.mkdir()
                (package / "__init__.py").write_text("")
                (package / "network_policy.py").write_text(adapter)
                environment["ASTRA_SCHEDULER_PATH"] = str(directory)
            if overrides:
                environment.update(overrides)
            binary = shutil.which(f"AstraSim_Analytical_{backend}")
            self.assertIsNotNone(binary, "revision marker present but binary missing")
            result = subprocess.run(
                [
                    binary,
                    f"--workload-configuration={directory / 'workload'}",
                    f"--system-configuration={directory / 'system.json'}",
                    f"--network-configuration={network_path}",
                    f"--remote-memory-configuration={directory / 'remote_memory.json'}",
                ],
                env=environment,
                cwd=directory,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if not success:
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                return result
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            rows = {}
            for rank in range(5):
                for line in (
                    (directory / f"event_timing.rank{rank}.log")
                    .read_text()
                    .splitlines()
                ):
                    marker, recorded_rank, event_id, stage, tick, period = line.split(
                        ","
                    )
                    self.assertEqual(marker, "ASTRA_EVENT_TIMING_V1")
                    self.assertEqual(int(recorded_rank), rank)
                    rows.setdefault(int(event_id), {})[stage] = (
                        int(tick) * int(period) / 1000
                    )
            self.assertEqual(set(rows), {event.event_id for event in events})
            return rows

    def test_actual_contention_order_and_phase_transport(self):
        for policy, expected in (
            ("fifo", [10, 12, 14, 16]),
            ("sjf", [10, 14, 12, 16]),
            ("ljf", [10, 16, 12, 14]),
            ("app-layer-criticality", [10, 16, 12, 14]),
        ):
            with self.subTest(policy=policy):
                rows = self.simulate(
                    policy, overrides={"ASTRA_POLICY_EVENTS": "/missing"}
                )
                self.assertEqual(
                    sorted(expected, key=lambda i: rows[i]["end"]), expected
                )
                self.assertLess(rows[16]["start"], rows[10]["end"])
                self.assertGreater(rows[10]["end"], rows[16]["ready"])
                for send in (10, 12, 14, 16):
                    self.assertGreaterEqual(rows[send + 1]["end"], rows[send]["end"])

    def test_native_default_fifo_needs_no_python_path_or_events(self):
        for policy in (None, "fifo"):
            rows = self.simulate(
                policy,
                overrides={
                    "ASTRA_SCHEDULER_PATH": "",
                    "ASTRA_POLICY_EVENTS": "/missing",
                },
            )
            self.assertEqual(
                sorted((10, 12, 14, 16), key=lambda i: rows[i]["end"]), [10, 12, 14, 16]
            )

    @unittest.skipUnless(
        "runtime-compute-policy-v1" in MARKERS, "requires compute hook"
    )
    def test_both_embedded_hooks_coexist_and_are_independent(self):
        for compute, expected in (("fifo", [100, 101, 102]), ("sjf", [100, 102, 101])):
            rows = self.simulate("app-layer-criticality", compute=compute)
            self.assertEqual(
                sorted((10, 12, 14, 16), key=lambda i: rows[i]["end"]), [10, 16, 12, 14]
            )
            self.assertEqual(sorted(expected, key=lambda i: rows[i]["start"]), expected)

    def test_embedding_failures_are_explicit(self):
        for policy, overrides, message in (
            ("unknown-policy", None, "unknown runtime network policy"),
            ("sjf", {"ASTRA_SCHEDULER_PATH": ""}, "ASTRA_SCHEDULER_PATH"),
        ):
            result = self.simulate(policy, overrides=overrides, success=False)
            self.assertIn(message, result.stderr)
        for expression, message in (
            ("True", "integer queue index"),
            ("-1", "ready snapshot"),
            ("999", "ready snapshot"),
            ("1/0", "ZeroDivisionError"),
        ):
            adapter = (
                "class Selector:\n"
                "    def choose(self, candidates):\n"
                f"        return {expression}\n"
                "def create_selector(policy): return Selector()\n"
            )
            result = self.simulate("sjf", adapter=adapter, success=False)
            self.assertIn(message, result.stderr)

    def test_phase_hook_also_compiles_and_runs_congestion_unaware(self):
        self.simulate("fifo", backend="Congestion_Unaware")


if __name__ == "__main__":
    unittest.main()
