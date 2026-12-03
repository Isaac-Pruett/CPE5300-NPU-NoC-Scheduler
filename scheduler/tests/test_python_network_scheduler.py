"""Python link-queue adapter contracts, without native simulator dependencies."""

import dataclasses
import subprocess
import sys
import unittest
from unittest.mock import patch

from schedulers.discovery import discover_schedulers
from schedulers.ljf import LongestJobFirst
from schedulers.network import NetworkTask, create_policy
from schedulers.prio_heap_on_fifo import PrioHeapOnFIFO
from schedulers.scheduler import Scheduler
from schedulers.sjf import ShortestJobFirst
from schedulers.task import Task
from speculative import Event, EventType


class PythonNetworkSchedulerTests(unittest.TestCase):
    def test_builtin_selection_and_stable_local_fifo_ties(self):
        for name, sizes, expected in (
            ("fifo", [90, 10, 200], 0),
            ("sjf", [90, 10, 200], 1),
            ("ljf", [90, 10, 200], 2),
            ("sjf", [90, 10, 10, 10, 200], 1),
            ("ljf", [10, 90, 90, 90, 20], 1),
        ):
            for snapshot in (sizes, tuple(sizes)):
                with self.subTest(name=name, sizes=snapshot):
                    self.assertEqual(create_policy(name).choose(snapshot), expected)
                    self.assertEqual(list(snapshot), sizes)
        for name in ("fifo", "sjf", "ljf"):
            policy = create_policy(name)
            for length in range(1, 12):
                self.assertEqual(policy.choose([7] * length), 0)

    def test_existing_sjf_admit_and_next_execute_once(self):
        with (
            patch.object(
                ShortestJobFirst,
                "admit",
                autospec=True,
                side_effect=ShortestJobFirst.admit,
            ) as admit,
            patch.object(
                ShortestJobFirst,
                "next",
                autospec=True,
                side_effect=ShortestJobFirst.next,
            ) as next_task,
        ):
            self.assertEqual(create_policy("sjf").choose([100, 2, 30]), 1)
        admit.assert_called_once()
        next_task.assert_called_once()
        scheduler, tasks = admit.call_args.args
        self.assertIs(next_task.call_args.args[0], scheduler)
        self.assertEqual([task.priority for task in tasks], [100, 2, 30])
        self.assertEqual(len(scheduler.prio_queue), 2)

    def test_dynamic_discovery_and_real_send_tasks(self):
        snapshots = []

        class CustomPolicy(Scheduler):
            def admit(self, tasks):
                snapshots.append(tuple(tasks))
                super().admit(tasks)

            def next(self):
                return self.queue[-1]

        with patch(
            "schedulers.discovery.discover_schedulers",
            return_value={"custom": CustomPolicy},
        ) as discover:
            policy = create_policy("custom")
            discover.assert_called_once_with(domain="network")
            self.assertEqual(policy.choose((23, 45)), 1)
        tasks = snapshots[0]
        for index, (task, size) in enumerate(zip(tasks, (23, 45), strict=True)):
            event = task.event
            event.validate(2)
            self.assertIsInstance(task, NetworkTask)
            self.assertEqual(task.scheduling_cost, size)
            self.assertEqual(task.estimated_cost, size)
            self.assertEqual(task.queue_index, index)
            self.assertEqual(event.event_id, index)
            self.assertIs(event.event_type, EventType.SEND)
            self.assertEqual((event.src, event.dst, event.rank), (0, 1, 0))
            self.assertEqual(event.bytes, size)
            self.assertIsNone(event.duration_us)
            self.assertTrue(event.tag.startswith("network"))

    def test_each_snapshot_has_fresh_policy_and_tasks(self):
        instances = []
        snapshots = []

        class SnapshotPolicy(ShortestJobFirst):
            def __init__(self):
                super().__init__()
                instances.append(self)

            def admit(self, tasks):
                snapshots.append(tuple(tasks))
                super().admit(tasks)

        with patch(
            "schedulers.discovery.discover_schedulers",
            return_value={"snapshot": SnapshotPolicy},
        ):
            policy = create_policy("snapshot")
        self.assertEqual(policy.choose([1, 100]), 0)
        self.assertEqual(policy.choose([200, 300]), 0)
        self.assertEqual(policy.choose([200, 300]), 0)
        self.assertEqual(len(instances), 3)
        self.assertIsNot(instances[0], instances[1])
        self.assertIsNot(snapshots[1][0], snapshots[2][0])
        self.assertTrue(all(len(instance.prio_queue) == 1 for instance in instances))

    def test_invalid_sizes_are_rejected_before_instantiating(self):
        with patch(
            "schedulers.discovery.discover_schedulers",
            return_value={"mock": unittest.mock.Mock()},
        ) as discover:
            policy = create_policy("mock")
        for sizes in (
            [],
            (),
            [0],
            [-1],
            [True],
            [False],
            [1.0],
            ["2"],
            [None],
            [1, 0],
            None,
            3,
            "12",
            {1, 2},
        ):
            with self.subTest(sizes=sizes), self.assertRaises(ValueError):
                policy.choose(sizes)
        discover.return_value["mock"].assert_not_called()

    def test_foreign_selection_rejected_even_if_equal_to_admitted_task(self):
        class ForeignPolicy(Scheduler):
            def next(self):
                return dataclasses.replace(self.queue[0])

        class NoSelection(Scheduler):
            def next(self):
                return None

        for factory in (ForeignPolicy, NoSelection):
            with patch(
                "schedulers.discovery.discover_schedulers",
                return_value={"bad": factory},
            ):
                policy = create_policy("bad")
            with self.assertRaisesRegex(ValueError, "outside the admitted snapshot"):
                policy.choose([10])

    def test_unknown_policy_is_rejected(self):
        for name in ("missing", "none", "network", "SJF", None):
            with self.subTest(name=name), self.assertRaises(ValueError):
                create_policy(name)

    def test_import_does_not_discover_or_register_an_adapter_scheduler(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from unittest.mock import patch\n"
                "with patch('schedulers.discovery.discover_schedulers') as discover:\n"
                "    import schedulers.network\n"
                "    discover.assert_not_called()\n",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        policies = discover_schedulers()
        self.assertEqual(set(policies), {"fifo", "sjf", "ljf", "sjf-w-aging"})

    def test_aging_uses_timestamps_to_promote_an_older_large_transfer(self):
        aging = create_policy("sjf-w-aging")
        self.assertEqual(aging.choose([500, 10], [0, 0], 0), 1)
        self.assertEqual(create_policy("sjf").choose([500, 10], [0, 5000], 5000), 1)
        self.assertEqual(aging.choose([500, 10], [0, 5000], 5000), 0)
        # Both have effective cost 100; the older queue entry wins the tie.
        self.assertEqual(aging.choose([500, 100], [0, 4000], 4000), 0)
        with self.assertRaisesRegex(ValueError, "requires network queue timestamps"):
            aging.choose([500, 10])

    def test_estimated_cost_fallback_override_and_zero(self):
        event = Event(0, EventType.COMPUTE, 0, "compute", duration_us=50)
        self.assertEqual(Task(event).estimated_cost, 50)
        self.assertEqual(Task(event, scheduling_cost=7).estimated_cost, 7)
        self.assertEqual(Task(event, scheduling_cost=0).estimated_cost, 0)
        for factory, expected in (
            (ShortestJobFirst, [0, 1, 2]),
            (LongestJobFirst, [2, 1, 0]),
        ):
            with self.subTest(factory=factory):
                tasks = [
                    Task(event, scheduling_cost=0),
                    Task(event, scheduling_cost=7),
                    Task(event),
                ]
                scheduler = factory()
                scheduler.admit(tasks)
                self.assertEqual(
                    [
                        next(
                            i for i, task in enumerate(tasks) if task is scheduler_task
                        )
                        for scheduler_task in (scheduler.next() for _ in tasks)
                    ],
                    expected,
                )
        self.assertEqual(event.duration_us, 50)
        send = Event(1, EventType.SEND, 0, "send", src=0, dst=1, bytes=10, tag="send")
        self.assertIsNone(Task(send).estimated_cost)

    def test_network_task_heap_ties_preserve_order_beyond_first_pop(self):
        scheduler = PrioHeapOnFIFO()
        tasks = [
            NetworkTask(
                Event(i, EventType.COMPUTE, 0, "compute"), priority=5, queue_index=i
            )
            for i in range(12)
        ]
        scheduler.admit(tasks)
        for task in tasks:
            self.assertIs(scheduler.next(), task)


if __name__ == "__main__":
    unittest.main()
