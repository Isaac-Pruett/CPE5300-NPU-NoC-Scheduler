"""Release-aware queue behavior, encoding, and simulator-enforced idle gaps."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from astra.configuration import load_config
from astra.event_timing import write_event_timings
from astra.run import BINARIES, apply_schedule, completed_ranks
from schedulers.fifo import Fifo
from schedulers.ljf import LongestJobFirst
from schedulers.sjf import ShortestJobFirst
from schedulers.task import Task
from speculative.event_model import Event, EventTrace, EventType


def arrival_trace(arrivals=(0, 0, 0)):
    return EventTrace(
        1,
        [
            Event(
                index,
                EventType.COMPUTE,
                0,
                f"task_{index}",
                duration_us=duration,
                arrival_us=arrival,
            )
            for index, (duration, arrival) in enumerate(zip((1000, 100, 10), arrivals))
        ],
    )


class ArrivalPlanningTests(unittest.TestCase):
    def test_running_job_is_not_preempted_and_future_jobs_are_not_selected(self):
        trace = arrival_trace([0, 100, 200])
        fifo = apply_schedule(trace, Fifo)
        sjf = apply_schedule(trace, ShortestJobFirst)
        self.assertEqual(fifo.parameters["compute_schedule"], {"0": [0, 1, 2]})
        self.assertEqual(sjf.parameters["compute_schedule"], {"0": [0, 2, 1]})
        by_id = {event.event_id: event for event in sjf.events}
        self.assertEqual(by_id[2].dependencies, [0])
        self.assertEqual(by_id[1].dependencies, [2])
        self.assertEqual([event.dependencies for event in trace.events], [[], [], []])

    def test_unsorted_releases_preserve_fifo_arrival_order(self):
        trace = arrival_trace([500, 0, 50])
        for policy in (Fifo, ShortestJobFirst, LongestJobFirst):
            with self.subTest(policy=policy.__name__):
                scheduled = apply_schedule(trace, policy)
                self.assertEqual(
                    scheduled.parameters["compute_schedule"], {"0": [1, 2, 0]}
                )
                self.assertEqual(
                    [event.arrival_us for event in scheduled.events], [500, 0, 50]
                )

    def test_arrivals_at_completion_boundary_are_eligible(self):
        trace = arrival_trace([0, 1000, 1000])
        self.assertEqual(
            apply_schedule(trace, ShortestJobFirst).parameters["compute_schedule"]["0"],
            [0, 2, 1],
        )

    def test_one_persistent_policy_dequeues_jobs_without_marking_them_finished(self):
        instances = []
        admitted = []

        class ObservedFIFO(Fifo):
            def __init__(self):
                super().__init__()
                instances.append(self)

            def admit(self, tasks):
                admitted.extend(tasks)
                super().admit(tasks)

        apply_schedule(
            arrival_trace([0, 100, 200]), ObservedFIFO
        )
        self.assertEqual(len(instances), 1)
        self.assertEqual(len(admitted), 3)
        self.assertTrue(all(not task.finished for task in admitted))
        self.assertEqual(instances[0].queue, [])

    def test_direct_repeated_selection_returns_each_task_once(self):
        expected = {
            Fifo: [0, 1, 2],
            ShortestJobFirst: [2, 1, 0],
            LongestJobFirst: [0, 1, 2],
        }
        for policy_type, order in expected.items():
            with self.subTest(policy=policy_type.__name__):
                policy = policy_type()
                tasks = [
                    Task(event=event) for event in arrival_trace().events
                ]
                policy.admit(tasks)
                self.assertEqual([policy.next().event.event_id for _ in tasks], order)
                with self.assertRaises(IndexError):
                    policy.next()
                self.assertTrue(all(not task.finished for task in tasks))

    def test_requeueing_policy_is_rejected(self):
        class BrokenFIFO(Fifo):
            def next(self):
                return self.queue[0]

        with self.assertRaisesRegex(ValueError, "dequeue"):
            apply_schedule(arrival_trace(), BrokenFIFO)

    def test_nonzero_multi_rank_arrivals_are_not_silently_misplanned(self):
        trace = EventTrace(
            2,
            [
                Event(0, EventType.COMPUTE, 0, "a", duration_us=1, arrival_us=100),
                Event(1, EventType.COMPUTE, 1, "b", duration_us=1),
            ],
        )
        with self.assertRaisesRegex(ValueError, "single-rank"):
            apply_schedule(trace, Fifo)

    def test_arrival_roundtrip_validation_and_chakra_attribute(self):
        from tracegen.spec_to_chakra import _convert_event

        event = Event(0, EventType.COMPUTE, 0, "a", duration_us=1, arrival_us=123)
        event.validate(1)
        self.assertEqual(Event.from_dict(event.to_dict()).arrival_us, 123)
        attrs = {attr.name: attr for attr in _convert_event(event, {}, 0).attr}
        self.assertEqual(attrs["arrival_us"].uint64_val, 123)
        self.assertEqual(
            Event.from_dict(
                {
                    "event_id": 1,
                    "event_type": "COMPUTE",
                    "rank": 0,
                    "name": "legacy",
                    "duration_us": 1,
                }
            ).arrival_us,
            0,
        )
        for invalid in (-1, True, 1.5, (2**64 - 1) // 1000 + 1):
            event.arrival_us = invalid
            with (
                self.subTest(invalid=invalid),
                self.assertRaisesRegex(ValueError, "arrival_us"),
            ):
                event.validate(1)


class ArrivalSimulationTests(unittest.TestCase):
    @unittest.skipUnless(
        all(shutil.which(binary) for binary in BINARIES.values()),
        "requires both container ASTRA binaries",
    )
    def test_release_wakeups_enforce_initial_and_mid_run_idle_on_both_backends(self):
        with tempfile.TemporaryDirectory() as directory:
            for backend in BINARIES:
                for policy in ("fifo", "sjf", "ljf"):
                    with self.subTest(backend=backend, policy=policy):
                        output = Path(directory) / backend / policy
                        from tracegen.spec_to_chakra import convert_trace

                        output.mkdir(parents=True)
                        trace = apply_schedule(arrival_trace([500, 2000, 2000]),
                                               {"fifo": Fifo, "sjf": ShortestJobFirst,
                                                "ljf": LongestJobFirst}[policy])
                        convert_trace(trace, output / "workload")
                        load_config("jetson_orin_nano", num_ranks=1,
                                    backend=backend).write_to(output)
                        environment = dict(os.environ)
                        environment["ASTRA_EVENT_TIMING_DIR"] = str(output)
                        result = subprocess.run(
                            [
                                shutil.which(BINARIES[backend]),
                                f"--workload-configuration={output / 'workload'}",
                                f"--system-configuration={output / 'system.json'}",
                                f"--network-configuration={output / 'network.yml'}",
                                f"--remote-memory-configuration={output / 'remote_memory.json'}",
                            ],
                            cwd=output, env=environment, capture_output=True,
                            text=True, timeout=30,
                        )
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                        ranks = completed_ranks(result.stdout, 1)
                        metadata, timings = write_event_timings(
                            (output / "event_timing.rank0.log").read_text(),
                            trace, ranks, output,
                        )
                        self.assertEqual(metadata["source"], "astra_sim_callbacks")
                        self.assertEqual(metadata["event_count"], 3)
                        rows = {row["event_id"]: row for row in timings}
                        self.assertEqual(rows[0]["start_us"], 500)
                        self.assertEqual(rows[0]["end_us"], 1500)
                        self.assertTrue(all(rows[i]["start_us"] >= 2000 for i in (1, 2)))
                        expected_order = [0, 1, 2] if policy != "sjf" else [0, 2, 1]
                        self.assertEqual([row["event_id"] for row in timings], expected_order)
                        # Idle time is not implemented as fake GPU work.
                        self.assertEqual(ranks["0"]["compute_cycles"], 1110000)
                        self.assertEqual(ranks["0"]["cycles"], 2110000)
                        for row in timings:
                            self.assertGreaterEqual(row["start_us"], row["arrival_us"])
                        self.assertTrue((output / "event_timing.csv").is_file())
                        self.assertTrue((output / "timesteps.json").is_file())


if __name__ == "__main__":
    unittest.main()
