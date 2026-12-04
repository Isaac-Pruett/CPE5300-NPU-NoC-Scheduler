"""Application-phase priority for compute tasks, without a network adapter."""

import unittest

from astra.planning import plan_single_processor
from schedulers.app_layer_criticality import AppLayerCriticality
from schedulers.task import Task
from speculative.event_model import Event, EventTrace, EventType


def compute_task(index, phase=None, duration=10, priority=None):
    return Task(
        Event(
            index,
            EventType.COMPUTE,
            0,
            f"compute-{index}",
            duration_us=duration,
            phase=phase,
        ),
        priority=priority,
    )


class AppLayerCriticalityTests(unittest.TestCase):
    def test_decode_precedes_prefill_independent_of_compute_duration(self):
        for phases, expected in (
            (["prefill", "decode"], [1, 0]),
            (["decode", "prefill"], [0, 1]),
        ):
            with self.subTest(phases=phases):
                tasks = [
                    compute_task(
                        index, phase, duration=10 if phase == "prefill" else 100
                    )
                    for index, phase in enumerate(phases)
                ]
                scheduler = AppLayerCriticality()
                scheduler.admit(tasks)
                self.assertEqual(
                    [scheduler.next().event.event_id for _ in tasks], expected
                )

    def test_missing_phases_preserve_fifo_order(self):
        tasks = [compute_task(0), compute_task(1)]
        scheduler = AppLayerCriticality()
        scheduler.admit(tasks)
        self.assertIs(scheduler.next(), tasks[0])
        self.assertIs(scheduler.next(), tasks[1])

    def test_equal_priorities_are_stable_across_admissions(self):
        tasks = [compute_task(index, "decode") for index in range(3)]
        scheduler = AppLayerCriticality()
        scheduler.admit(tasks[:2])
        scheduler.admit(tasks[2])
        self.assertEqual([scheduler.next().event.event_id for _ in tasks], [0, 1, 2])

    def test_explicit_priorities_are_preserved_and_unlabeled_work_is_last(self):
        tasks = [
            compute_task(0),
            compute_task(1, "decode", priority=5),
            compute_task(2, "prefill", priority=1),
            compute_task(3, "decode"),
        ]
        scheduler = AppLayerCriticality()
        scheduler.admit(tasks)
        self.assertEqual([task.priority for task in tasks], [None, 5, 1, 2])
        self.assertEqual([scheduler.next().event.event_id for _ in tasks], [2, 3, 1, 0])

    def test_compute_planning_preserves_dependencies_and_input(self):
        tasks = [
            compute_task(0, "prefill"),
            compute_task(1, "decode"),
            compute_task(2, "decode"),
        ]
        tasks[1].event.dependencies = [0]
        trace = EventTrace(1, [task.event for task in tasks])
        before = trace.to_dict()
        scheduled = plan_single_processor(trace, AppLayerCriticality)
        self.assertEqual(scheduled.parameters["compute_schedule"], {"0": [2, 0, 1]})
        scheduled.validate()
        self.assertEqual(trace.to_dict(), before)


if __name__ == "__main__":
    unittest.main()
