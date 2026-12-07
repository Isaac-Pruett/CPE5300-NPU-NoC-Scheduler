# AI-generated.
"""Request latency for the synthetic prefill-decode-many event layout."""

import math
import re
from itertools import pairwise
from statistics import mean

from speculative.event_model import EventTrace, EventType

_NAME = re.compile(
    r"request_(0|[1-9]\d*)_(prefill|decode_([1-9]\d*))_"
    r"(stage_0|send_activation|recv_activation|stage_1|send_token|recv_token)"
)
_ROLES = {
    "stage_0": EventType.COMPUTE,
    "send_activation": EventType.SEND,
    "recv_activation": EventType.RECV,
    "stage_1": EventType.COMPUTE,
    "send_token": EventType.SEND,
    "recv_token": EventType.RECV,
}


def _number(value, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{label} must be a finite non-negative number") from error
    if isinstance(value, bool) or not math.isfinite(number) or number < 0:
        raise ValueError(f"{label} must be a finite non-negative number")
    return number


def _integer(value, label: str) -> int:
    # Do not round IDs through float: callback IDs must match exactly.
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{label} must be an integer") from error
    if isinstance(value, bool) or (not isinstance(value, str) and number != value):
        raise ValueError(f"{label} must be an integer")
    return number


def request_metrics(rows: list[dict], trace: EventTrace) -> dict:
    """Summarize original callback rows (numeric or ``csv.DictReader`` strings).

    Only the synthetic multi-request, two-stage pipeline layout is supported.
    Every trace event must have exactly one matching timing row with ``rank``,
    ``event_id``, ``name``, ``ready_us``, ``start_us``, and ``end_us``. If supplied,
    ``event_type`` and ``phase`` must also match. Missing callbacks are never
    estimated from durations, sends, rank completion, or other requests.

    Return keys: ``mean_flow_us``, ``worst_flow_us``,
    ``mean_prefill_feedback_latency_us``, ``mean_decode_span_us``, and ``requests``.
    Each request contains ``request_id``, ``arrival_us``, ``completion_us``,
    ``flow_us``, ``prefill_feedback_latency_us``, ``decode_span_us``,
    ``decode_feedback_gaps_us``, and ``mean_decode_feedback_gap_us``.
    Gaps include prefill-feedback to decode-1-feedback, then successive decode
    feedbacks. Equal timestamps (zero gaps) are valid. Prefill feedback latency
    is a synthetic pipeline proxy, NOT real-model time to first token (TTFT).
    Arrival comes from the initial stage's workload release, not observed ready.
    Invalid/unsupported traces or incomplete/malformed rows raise ``ValueError``.
    Inputs are not modified; requests are returned in request-ID order.
    """
    trace.validate()
    request_count = trace.num_ranks - 1
    if request_count < 1:
        raise ValueError(
            "unsupported trace: expected request source ranks and a destination"
        )
    if (
        "requests" in trace.parameters
        and _integer(trace.parameters["requests"], "requests") != request_count
    ):
        raise ValueError("requests metadata does not match trace.num_ranks - 1")

    events_by_name = {}
    steps = {request_id: set() for request_id in range(request_count)}
    for event in trace.events:
        match = _NAME.fullmatch(event.name)
        if match is None or event.name in events_by_name:
            raise ValueError(f"unsupported or duplicate event name: {event.name}")
        request_id = int(match[1])
        step = int(match[3]) if match[3] else 0
        role = match[4]
        if request_id not in steps:
            raise ValueError(f"unsupported request ID in {event.name}")
        destination = request_count
        rank = (
            destination
            if role in {"recv_activation", "stage_1", "send_token"}
            else request_id
        )
        phase = "decode" if step else "prefill"
        if (
            event.rank != rank
            or event.event_type != _ROLES[role]
            or event.phase != phase
        ):
            raise ValueError(f"unsupported event rank/type/phase: {event.name}")
        if event.event_type != EventType.COMPUTE:
            src, dst = (
                (destination, request_id)
                if "token" in role
                else (request_id, destination)
            )
            if (event.src, event.dst) != (src, dst):
                raise ValueError(f"unsupported communication endpoints: {event.name}")
        events_by_name[event.name] = event
        steps[request_id].add(step)

    decode_count = max(steps[0], default=0)
    if decode_count < 1:
        raise ValueError("trace must contain a positive decode count")
    if (
        "decode_tokens" in trace.parameters
        and _integer(trace.parameters["decode_tokens"], "decode_tokens") != decode_count
    ):
        raise ValueError("decode_tokens metadata does not match actual events")
    expected_names = {
        f"request_{request_id}_{'prefill' if step == 0 else f'decode_{step}'}_{role}"
        for request_id in steps
        for step in range(decode_count + 1)
        for role in _ROLES
    }
    if set(events_by_name) != expected_names:
        raise ValueError(
            "unsupported/incomplete trace: missing or extra expected request events"
        )

    expected = {(event.rank, event.event_id): event for event in trace.events}
    observed = {}
    for row in rows:
        try:
            key = (_integer(row["rank"], "rank"), _integer(row["event_id"], "event_id"))
            if key not in expected or key in observed:
                raise ValueError(f"unexpected or duplicate timing row: {key}")
            event = expected[key]
            if row["name"] != event.name or any(
                field in row and row[field] != value
                for field, value in (
                    ("event_type", event.event_type.value),
                    ("phase", event.phase),
                )
            ):
                raise ValueError(f"timing row metadata does not match event {key}")
            ready, start, end = (
                _number(row[field], f"event {key} {field}")
                for field in ("ready_us", "start_us", "end_us")
            )
            if not event.arrival_us <= ready <= start <= end:
                raise ValueError(
                    f"invalid timing order or readiness before arrival: {key}"
                )
            observed[key] = (ready, end)
        except KeyError as error:
            raise ValueError(f"missing timing row field: {error.args[0]}") from error
    if set(observed) != set(expected):
        raise ValueError("incomplete timing rows: missing expected event callbacks")

    def end_time(name):
        event = events_by_name[name]
        return observed[(event.rank, event.event_id)][1]

    requests: list[dict] = []
    for request_id in range(request_count):
        prefix = f"request_{request_id}_"
        arrival = float(events_by_name[prefix + "prefill_stage_0"].arrival_us)
        feedback = [end_time(prefix + "prefill_recv_token")] + [
            end_time(prefix + f"decode_{step}_recv_token")
            for step in range(1, decode_count + 1)
        ]
        if feedback[0] < arrival or any(a > b for a, b in pairwise(feedback)):
            raise ValueError(f"non-monotonic feedback times for request {request_id}")
        gaps = [b - a for a, b in pairwise(feedback)]
        requests.append(
            {
                "request_id": request_id,
                "arrival_us": arrival,
                "completion_us": feedback[-1],
                "flow_us": feedback[-1] - arrival,
                "prefill_feedback_latency_us": feedback[0] - arrival,
                "decode_span_us": feedback[-1] - feedback[0],
                "decode_feedback_gaps_us": gaps,
                "mean_decode_feedback_gap_us": mean(gaps),
            }
        )
    return {
        "mean_flow_us": mean(item["flow_us"] for item in requests),
        "worst_flow_us": max(item["flow_us"] for item in requests),
        "mean_prefill_feedback_latency_us": mean(
            item["prefill_feedback_latency_us"] for item in requests
        ),
        "mean_decode_span_us": mean(item["decode_span_us"] for item in requests),
        "requests": requests,
    }
