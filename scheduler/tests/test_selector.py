"""Shared ready-snapshot selection behavior for both runtime adapters."""

import unittest

from astra.compute_policy import ComputeSelector
from astra.network_policy import NetworkSelector
from astra.selector import Selector
from schedulers.fifo import Fifo
from schedulers.task import Task
from speculative.event_model import Event, EventType


def make_tasks():
    return [
        Task(Event(10, EventType.COMPUTE, 0, "long", duration_us=100)),
        Task(Event(20, EventType.COMPUTE, 0, "short", duration_us=10)),
    ]


class SelectorTests(unittest.TestCase):
    def test_both_adapters_inherit_shared_selector(self):
        self.assertTrue(issubclass(ComputeSelector, Selector))
        self.assertTrue(issubclass(NetworkSelector, Selector))

    def test_select_returns_index_not_event_id(self):
        self.assertEqual(Selector("fifo").select(make_tasks()), 0)
        self.assertEqual(Selector("sjf").select(make_tasks()), 1)

    def test_unknown_policy_and_empty_snapshot_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown runtime"):
            Selector("missing-policy")
        with self.assertRaisesRegex(ValueError, "requires candidates"):
            Selector("fifo").select([])

    def test_policy_can_reorder_admission_list_without_changing_original_indices(self):
        class Reverse(Fifo):
            def admit(self, tasks):
                tasks.reverse()
                super().admit(tasks)

        tasks = make_tasks()
        selector = Selector("fifo")
        selector.policy_factory = Reverse
        self.assertEqual(selector.select(tasks), 1)
        self.assertEqual([task.event.event_id for task in tasks], [10, 20])

    def test_changing_id_during_admission_is_rejected(self):
        class Mutating(Fifo):
            def admit(self, tasks):
                tasks[0].event.event_id = tasks[1].event.event_id
                super().admit(tasks)

        selector = Selector("fifo")
        selector.policy_factory = Mutating
        with self.assertRaisesRegex(ValueError, "changed the selected event ID"):
            selector.select(make_tasks())


if __name__ == "__main__":
    unittest.main()
