"""Regression checks for TP4 ring dependencies and fixed study parameters."""

import inspect
import unittest

from speculative.event_model import EventTrace, EventType
from workloads.disaggregated_prefill_decode import (
    build_development_trace,
    build_disaggregated_4p4d,
)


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
                previous = {
                    rank: {
                        event.event_id
                        for event in trace.events
                        if event.name == f"{phase}_L{layer}" and event.rank == rank
                    }
                    for rank in ranks
                }
                for operation in ("attn", "mlp"):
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
                            if event.name == f"{phase}_L1" and event.rank == rank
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
        self.assertEqual(len(decode), 15 * 4)
        self.assertTrue(any(event.name == "dec15_L0" for event in decode))
        self.assertFalse(any(event.name == "dec16_L0" for event in decode))
        self.assertEqual(trace.parameters["kv_bytes_per_rank"] * 80, 335_544_320)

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


if __name__ == "__main__":
    unittest.main()
