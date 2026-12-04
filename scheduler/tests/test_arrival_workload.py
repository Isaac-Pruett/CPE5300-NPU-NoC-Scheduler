"""Generic event release validation and serialization, without a demo workload."""

import unittest

from speculative.event_model import Event, EventTrace, EventType

MAX_ARRIVAL_US = (2**64 - 1) // 1000


class ArrivalWorkloadTests(unittest.TestCase):
    def test_default_arrivals_and_legacy_round_trip(self):
        event = Event(0, EventType.COMPUTE, 0, "compute", duration_us=4)
        self.assertEqual(event.arrival_us, 0)
        legacy = event.to_dict()
        legacy.pop("arrival_us", None)
        self.assertEqual(Event.from_dict(legacy).arrival_us, 0)

    def test_unsorted_and_simultaneous_releases_round_trip_without_dependencies(self):
        for arrivals in ([40, 0, 10], [0, 0, 0], [5, 5, 20]):
            with self.subTest(arrivals=arrivals):
                trace = EventTrace(
                    1,
                    [
                        Event(
                            index,
                            EventType.COMPUTE,
                            0,
                            f"task_{index}",
                            duration_us=4,
                            arrival_us=arrival,
                        )
                        for index, arrival in enumerate(arrivals)
                    ],
                )
                trace.validate()
                restored = EventTrace.from_dict(trace.to_dict())
                self.assertEqual(restored.to_dict(), trace.to_dict())
                self.assertEqual(
                    [event.arrival_us for event in restored.events], arrivals
                )
                self.assertTrue(
                    all(not event.dependencies for event in restored.events)
                )
                self.assertNotIn("compute_schedule", restored.parameters)

    def test_invalid_event_arrivals_are_rejected(self):
        for arrival in (-1, True, False, 1.0, "1", None, MAX_ARRIVAL_US + 1):
            with (
                self.subTest(arrival=arrival),
                self.assertRaisesRegex(ValueError, "arrival_us"),
            ):
                Event(
                    0,
                    EventType.COMPUTE,
                    0,
                    "compute",
                    duration_us=1,
                    arrival_us=arrival,
                ).validate(1)

    def test_arrival_timestamp_boundary_is_valid(self):
        for arrival in (0, MAX_ARRIVAL_US):
            with self.subTest(arrival=arrival):
                event = Event(
                    0,
                    EventType.COMPUTE,
                    0,
                    "compute",
                    duration_us=0,
                    arrival_us=arrival,
                )
                event.validate(1)
                self.assertEqual(Event.from_dict(event.to_dict()).arrival_us, arrival)


if __name__ == "__main__":
    unittest.main()
