"""Shared single-resource planning, independent of workload generators."""

import unittest

from astra.configuration import load_config
from astra.planning import plan_single_processor
from astra.run import apply_schedule
from schedulers.fifo import Fifo
from schedulers.ljf import LongestJobFirst
from schedulers.sjf import ShortestJobFirst
from speculative.event_model import Event, EventTrace, EventType


def compute_trace(durations=(1000, 100, 10)):
    return EventTrace(
        1,
        [
            Event(index, EventType.COMPUTE, 0, f"task_{index}", duration_us=duration)
            for index, duration in enumerate(durations)
        ],
    )


class SingleResourcePlanningTests(unittest.TestCase):
    def test_independent_jobs_get_policy_order_without_mutating_input(self):
        trace = compute_trace()
        original = trace.to_dict()
        for policy, order in (
            (Fifo, [0, 1, 2]),
            (ShortestJobFirst, [2, 1, 0]),
            (LongestJobFirst, [0, 1, 2]),
        ):
            with self.subTest(policy=policy.__name__):
                scheduled = apply_schedule(trace, policy)
                self.assertEqual(scheduled.parameters["compute_schedule"], {"0": order})
                by_id = {event.event_id: event for event in scheduled.events}
                self.assertEqual(by_id[order[0]].dependencies, [])
                for previous, current in zip(order, order[1:]):
                    self.assertEqual(by_id[current].dependencies, [previous])
                self.assertEqual(
                    sum(event.duration_us for event in scheduled.events), 1110
                )
                scheduled.validate()
        self.assertEqual(trace.to_dict(), original)

    def test_policy_ordering_preserves_all_jobs_and_equal_work(self):
        trace = compute_trace([37, 900, 12, 400, 81, 5])
        orders = {}
        for policy in (ShortestJobFirst, Fifo, LongestJobFirst):
            scheduled = plan_single_processor(trace, policy)
            order = scheduled.parameters["compute_schedule"]["0"]
            self.assertCountEqual(order, range(len(trace.events)))
            self.assertEqual(
                [event.duration_us for event in scheduled.events],
                [event.duration_us for event in trace.events],
            )
            orders[policy] = order
        self.assertEqual(orders[Fifo], list(range(6)))
        self.assertEqual(orders[ShortestJobFirst], [5, 2, 0, 4, 3, 1])
        self.assertEqual(orders[LongestJobFirst], [1, 3, 4, 0, 2, 5])

    def test_dependencies_take_precedence_over_policy_preference(self):
        trace = compute_trace()
        trace.events[2].dependencies = [0]
        scheduled = plan_single_processor(trace, ShortestJobFirst)
        self.assertEqual(scheduled.parameters["compute_schedule"], {"0": [1, 0, 2]})
        self.assertIn(0, scheduled.events[2].dependencies)
        self.assertEqual(trace.events[2].dependencies, [0])

    def test_planner_rejects_multiple_ranks_and_communication(self):
        traces = [
            EventTrace(2, [Event(0, EventType.COMPUTE, 0, "compute", duration_us=1)]),
            EventTrace(
                2,
                [
                    Event(0, EventType.SEND, 0, "send", src=0, dst=1, bytes=4, tag="x"),
                    Event(1, EventType.RECV, 1, "recv", src=0, dst=1, bytes=4, tag="x"),
                ],
            ),
        ]
        for trace in traces:
            with (
                self.subTest(trace=trace.to_dict()),
                self.assertRaisesRegex(ValueError, "one compute-only rank"),
            ):
                plan_single_processor(trace, Fifo)

    def test_dependency_deadlock_is_rejected(self):
        trace = compute_trace([1, 2])
        trace.events[0].dependencies = [1]
        trace.events[1].dependencies = [0]
        with self.assertRaisesRegex(ValueError, "dependency cycle"):
            plan_single_processor(trace, Fifo)

    def test_jetson_is_singleton_and_rejects_two_rank_workloads(self):
        self.assertEqual(load_config("jetson_orin_nano", num_ranks=1).num_ranks, 1)
        with self.assertRaisesRegex(ValueError, "requires 2"):
            load_config("jetson_orin_nano", num_ranks=2)


if __name__ == "__main__":
    unittest.main()
