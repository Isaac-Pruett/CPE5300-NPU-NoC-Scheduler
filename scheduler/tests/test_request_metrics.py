"""Request metrics use complete observed callbacks, not declared durations."""

import copy
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from astra.request_metrics import request_metrics
from speculative.event_model import EventTrace
from workloads.prefill_decode_many import build_prefill_decode_many


class RequestMetricsTests(unittest.TestCase):
    def setUp(self):
        self.trace = build_prefill_decode_many(
            requests_num=2,
            decode_tokens=2,
            request_interval_us=100,
        )
        self.rows: list[dict] = []
        for event in self.trace.events:
            request_id = int(event.name.split("_")[1])
            arrival = request_id * 100
            self.rows.append(
                {
                    "rank": event.rank,
                    "event_id": event.event_id,
                    "name": event.name,
                    "event_type": event.event_type.value,
                    "phase": event.phase,
                    "ready_us": arrival + 10,
                    "start_us": arrival + 20,
                    "end_us": arrival + 30,
                }
            )
        for request_id, feedback in enumerate(((100, 130, 180), (160, 180, 210))):
            labels = ("prefill", "decode_1", "decode_2")
            for label, end in zip(labels, feedback):
                self.row(f"request_{request_id}_{label}_recv_token")["end_us"] = end

    def row(self, name):
        return next(row for row in self.rows if row["name"] == name)

    def test_exact_schema_and_release_to_final_feedback_metrics(self):
        before = copy.deepcopy(self.rows)
        trace_before = self.trace.to_dict()
        result = request_metrics(self.rows, self.trace)
        self.assertEqual(
            result,
            {
                "mean_flow_us": 145.0,
                "worst_flow_us": 180.0,
                "mean_prefill_feedback_latency_us": 80.0,
                "mean_decode_span_us": 65.0,
                "requests": [
                    {
                        "request_id": 0,
                        "arrival_us": 0.0,
                        "completion_us": 180.0,
                        "flow_us": 180.0,
                        "prefill_feedback_latency_us": 100.0,
                        "decode_span_us": 80.0,
                        "decode_feedback_gaps_us": [30.0, 50.0],
                        "mean_decode_feedback_gap_us": 40.0,
                    },
                    {
                        "request_id": 1,
                        "arrival_us": 100.0,
                        "completion_us": 210.0,
                        "flow_us": 110.0,
                        "prefill_feedback_latency_us": 60.0,
                        "decode_span_us": 50.0,
                        "decode_feedback_gaps_us": [20.0, 30.0],
                        "mean_decode_feedback_gap_us": 25.0,
                    },
                ],
            },
        )
        self.assertEqual(self.rows, before)
        self.assertEqual(self.trace.to_dict(), trace_before)

    def test_csv_rows_and_json_trace_round_trip(self):
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
        writer.writeheader()
        writer.writerows(reversed(self.rows))
        stream.seek(0)
        with tempfile.TemporaryDirectory() as directory:
            path = self.trace.write_json(Path(directory) / "events.json")
            result = request_metrics(
                list(csv.DictReader(stream)), EventTrace.read_json(path)
            )
        self.assertEqual(result, request_metrics(self.rows, self.trace))
        json.dumps(result, allow_nan=False)

    def test_rank_count_and_actual_names_not_workload_label_or_id_order(self):
        expected = request_metrics(self.rows, self.trace)
        self.trace.parameters = {"workload": "an-unrelated-label"}
        remap = {
            event.event_id: 1000 + event.event_id * 3 for event in self.trace.events
        }
        for event in self.trace.events:
            event.event_id = remap[event.event_id]
            event.dependencies = [remap[key] for key in event.dependencies]
        for row in self.rows:
            row["event_id"] = remap[row["event_id"]]
        self.trace.events.reverse()
        self.rows.reverse()
        self.assertEqual(request_metrics(self.rows, self.trace), expected)

    def test_completion_is_receipt_not_send_or_rank_makespan(self):
        expected = request_metrics(self.rows, self.trace)
        for row in self.rows:
            if not row["name"].endswith("recv_token"):
                row["end_us"] = 10000.0
        self.assertEqual(request_metrics(self.rows, self.trace), expected)

    def test_equal_feedback_timestamps_and_fractional_microseconds(self):
        for label in ("prefill", "decode_1", "decode_2"):
            self.row(f"request_0_{label}_recv_token")["end_us"] = 100.25
        result = request_metrics(self.rows, self.trace)["requests"][0]
        self.assertEqual(result["prefill_feedback_latency_us"], 100.25)
        self.assertEqual(result["decode_feedback_gaps_us"], [0.0, 0.0])
        self.assertEqual(result["decode_span_us"], 0.0)
        self.assertEqual(result["mean_decode_feedback_gap_us"], 0.0)

    def test_missing_callbacks_including_non_metric_events_are_rejected(self):
        for index in range(len(self.rows)):
            with self.subTest(missing=self.rows[index]["name"]):
                rows = self.rows[:index] + self.rows[index + 1 :]
                with self.assertRaisesRegex(ValueError, "incomplete timing"):
                    request_metrics(rows, self.trace)
        with self.assertRaisesRegex(ValueError, "incomplete timing"):
            request_metrics([], self.trace)

    def test_duplicate_unknown_or_mismatched_rows_are_rejected(self):
        for changes in (
            {},
            {"event_id": 9999},
            {"rank": 999},
            {"name": "wrong"},
            {"event_type": "SEND"},
            {"phase": "decode"},
            {"event_id": 0.5},
            {"rank": True},
            {"event_id": "0.5"},
        ):
            rows = copy.deepcopy(self.rows)
            if not changes:
                rows.append(dict(rows[0]))
            else:
                rows[0].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                request_metrics(rows, self.trace)

    def test_missing_required_fields_raise_value_error(self):
        for field in ("rank", "event_id", "name", "ready_us", "start_us", "end_us"):
            rows = copy.deepcopy(self.rows)
            del rows[0][field]
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "missing timing row field"),
            ):
                request_metrics(rows, self.trace)

    def test_invalid_times_rejected_on_every_row_not_only_feedback(self):
        for field in ("ready_us", "start_us", "end_us"):
            for value in (-1, "nan", float("inf"), "-inf", None, "", "oops", True):
                rows = copy.deepcopy(self.rows)
                rows[0][field] = value
                with (
                    self.subTest(field=field, value=value),
                    self.assertRaises(ValueError),
                ):
                    request_metrics(rows, self.trace)
        for changes in ({"ready_us": 21}, {"start_us": 31}):
            rows = copy.deepcopy(self.rows)
            rows[0].update(changes)
            with (
                self.subTest(changes=changes),
                self.assertRaisesRegex(ValueError, "timing order"),
            ):
                request_metrics(rows, self.trace)
        self.row("request_1_prefill_stage_0")["ready_us"] = 99
        with self.assertRaisesRegex(ValueError, "before arrival"):
            request_metrics(self.rows, self.trace)

    def test_feedback_must_be_monotonic_in_decode_step_order(self):
        self.row("request_0_decode_1_recv_token")["end_us"] = 99
        with self.assertRaisesRegex(ValueError, "non-monotonic feedback"):
            request_metrics(self.rows, self.trace)
        self.row("request_0_decode_1_recv_token")["end_us"] = 181
        with self.assertRaisesRegex(ValueError, "non-monotonic feedback"):
            request_metrics(self.rows, self.trace)

    def test_metadata_must_agree_with_events_when_present(self):
        for key in ("requests", "decode_tokens"):
            for value in (0, -1, 1, 3, True, None, "bad", 2.5):
                trace = copy.deepcopy(self.trace)
                trace.parameters[key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    request_metrics(self.rows, trace)

    def test_unsupported_event_layout_and_duplicate_names_rejected(self):
        for name in (
            "unrelated",
            "request_9_prefill_stage_0",
            "request_0_decode_0_stage_0",
            "request_0_prefill_send_activation",
        ):
            trace = copy.deepcopy(self.trace)
            trace.events[0].name = name
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(ValueError, "unsupported|duplicate"),
            ):
                request_metrics(self.rows, trace)
        trace = copy.deepcopy(self.trace)
        trace.events[0].phase = "decode"
        with self.assertRaisesRegex(ValueError, "unsupported"):
            request_metrics(self.rows, trace)

    def test_missing_or_noncontiguous_decode_steps_rejected_from_trace(self):
        for removed in ("decode_1", "decode_2"):
            trace = copy.deepcopy(self.trace)
            trace.parameters.pop("decode_tokens")
            trace.events = [
                event
                for event in trace.events
                if f"request_1_{removed}_" not in event.name
            ]
            ids = {event.event_id for event in trace.events}
            for event in trace.events:
                event.dependencies = [key for key in event.dependencies if key in ids]
            with (
                self.subTest(removed=removed),
                self.assertRaisesRegex(ValueError, "incomplete trace"),
            ):
                request_metrics(self.rows, trace)

    def test_positive_decode_count_required_even_without_metadata(self):
        self.trace.parameters.pop("decode_tokens")
        self.trace.events = [
            event for event in self.trace.events if "_prefill_" in event.name
        ]
        with self.assertRaisesRegex(ValueError, "positive decode count"):
            request_metrics(self.rows, self.trace)

    def test_single_request_single_decode(self):
        trace = build_prefill_decode_many(requests_num=1, decode_tokens=1)
        rows = [
            row
            for row in self.rows
            if row["name"].startswith("request_0_") and "decode_2" not in row["name"]
        ]
        # Reuse the original IDs, but the destination is now rank 1.
        by_id = {event.event_id: event for event in trace.events}
        rows = [dict(row, rank=by_id[row["event_id"]].rank) for row in rows]
        result = request_metrics(rows, trace)
        self.assertEqual(result["mean_flow_us"], 130.0)
        self.assertEqual(result["requests"][0]["decode_feedback_gaps_us"], [30.0])


if __name__ == "__main__":
    unittest.main()
