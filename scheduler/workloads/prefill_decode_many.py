from __future__ import annotations

import argparse
from pathlib import Path

from speculative.event_model import Event, EventTrace, EventType


def build_prefill_decode_many(
    decode_tokens: int = 4,
    prefill_compute_us: int = 1000,
    decode_compute_us: int = 100,
    prefill_bytes: int = 1048576,
    decode_bytes: int = 4096,
    requests_num: int = 3,
    request_interval_us: int = 100,
) -> EventTrace:

    if decode_tokens < 1:
        raise ValueError("decode_tokens must be positive")
    if min(prefill_compute_us, decode_compute_us) < 0:
        raise ValueError("compute durations must be non-negative")
    if min(prefill_bytes, decode_bytes) < 1:
        raise ValueError("activation byte counts must be positive")

    if requests_num < 1:
        raise ValueError("requests must be positive")

    if request_interval_us < 0:
        raise ValueError("request_interval_us must be non-negative")

    destination_rank = requests_num
    num_ranks = requests_num + 1

    events: list[Event] = []
    last: dict[tuple[int, int], int] = {}  # key :: (Request, Rank)

    def append(
        kind: EventType, rank: int, name: str, phase: str, request_id: int, **fields
    ) -> None:

        key = (request_id, rank)

        event = Event(
            event_id=len(events),
            event_type=kind,
            rank=rank,
            name=name,
            phase=phase,
            dependencies=[last[key]] if key in last else [],
            **fields,
        )
        events.append(event)
        last[key] = event.event_id

    for request_id in range(requests_num):
        source_rank = request_id
        arrival_us = request_id * request_interval_us

        for step in range(decode_tokens + 1):
            phase = "prefill" if step == 0 else "decode"
            label = f"request_{request_id}_" + (
                "prefill" if step == 0 else f"decode_{step}"
            )
            duration = prefill_compute_us if step == 0 else decode_compute_us
            size = prefill_bytes if step == 0 else decode_bytes

            append(
                EventType.COMPUTE,
                source_rank,
                f"{label}_stage_0",
                phase,
                request_id,
                duration_us=duration,
                arrival_us=arrival_us if step == 0 else 0,
            )

            fields = {
                "src": source_rank,
                "dst": destination_rank,
                "bytes": size,
                "tag": f"{label}_activation",
            }

            append(
                EventType.SEND,
                source_rank,
                f"{label}_send_activation",
                phase,
                request_id,
                **fields,
            )
            append(
                EventType.RECV,
                destination_rank,
                f"{label}_recv_activation",
                phase,
                request_id,
                **fields,
            )

            append(
                EventType.COMPUTE,
                destination_rank,
                f"{label}_stage_1",
                phase,
                request_id,
                duration_us=duration,
            )

            fields = {
                "src": destination_rank,
                "dst": source_rank,
                "bytes": 4,  # synth
                "tag": f"{label}_feedback",
            }

            append(
                EventType.SEND,
                destination_rank,
                f"{label}_send_token",
                phase,
                request_id,
                **fields,
            )
            append(
                EventType.RECV,
                source_rank,
                f"{label}_recv_token",
                phase,
                request_id,
                **fields,
            )

    trace = EventTrace(
        num_ranks=num_ranks,
        events=events,
        parameters={
            "workload": "prefill_decode_pipeline",
            "timing_source": "synthetic",
            "decode_tokens": decode_tokens,
            "prefill_compute_us": prefill_compute_us,
            "decode_compute_us": decode_compute_us,
            "prefill_bytes": prefill_bytes,
            "decode_bytes": decode_bytes,
            "requests": requests_num,
            "request_interval_us": request_interval_us,
        },
    )
    trace.validate()
    return trace


def add_workload_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--decode-tokens", type=int, default=4)
    parser.add_argument("--prefill-compute-us", type=int, default=1000)
    parser.add_argument("--decode-compute-us", type=int, default=100)
    parser.add_argument("--prefill-bytes", type=int, default=1048576)
    parser.add_argument("--decode-bytes", type=int, default=4096)
    parser.add_argument("--requests-num", type=int, default=10)
    parser.add_argument("--request-interval-us", type=int, default=50000)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_workload_arguments(parser)
    parser.add_argument(
        "--output", type=Path, default=Path("traces/prefill_decode_many_events.json")
    )

    args = parser.parse_args()
    trace = build_prefill_decode_many(
        **{key: value for key, value in vars(args).items() if key != "output"}
    )
    print(trace.write_json(args.output))


if __name__ == "__main__":
    main()
