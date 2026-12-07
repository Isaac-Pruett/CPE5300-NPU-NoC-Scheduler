# AI-generated. Read ./selector.py first. Dispatches the scheduler according to compute needs.

"""Live ASTRA compute-policy adapter (runtime-compute-policy-v1).

Embedding protocol: create_selector(policy_name, events_path, rank) returns an
object whose choose(candidate_ids) returns an **event ID**, never a list index.
ASTRA supplies only released, dependency-free COMPUTE nodes on an idle resource,
ordered by first observed readiness then event ID. Python never predicts network
completion, changes dependencies, or advances a clock.

Each choice recreates the discovered scheduler and admits fresh nonpreemptible
Tasks for exactly that snapshot. FIFO/ties preserve the supplied readiness order;
policy state does not persist between decisions. In particular this interface is
not a time-slicing/preemptive scheduler interface. The original EventTrace sidecar
is required, retaining phase, duration, and application metadata for policies.

The embedding uses ASTRA_SCHEDULER_PATH (the directory containing astra/ and
schedulers/), ASTRA_COMPUTE_POLICY (default 'none'), and ASTRA_POLICY_EVENTS (the
original events.json). 'none' bypasses the embedding entirely in C++.
"""

from pathlib import Path

from astra.selector import Selector
from schedulers.task import Task
from speculative.event_model import Event, EventTrace, EventType


class ComputeSelector(Selector):
    resource = "compute"

    def __init__(self, policy_name: str, events_path: str | Path, rank: int):
        super().__init__(policy_name)
        trace = EventTrace.read_json(events_path)
        if type(rank) is not int or not 0 <= rank < trace.num_ranks:
            raise ValueError(f"invalid runtime compute rank {rank!r}")

        self.events = {
            event.event_id: event
            for event in trace.events
            if event.rank == rank and event.event_type is EventType.COMPUTE
        }
        self.rank = rank

    def choose(self, candidate_ids: list[int]) -> int:
        """Select one supplied event ID; malformed policy results fail explicitly."""
        if not candidate_ids:
            raise ValueError("runtime compute selection requires candidates")
        if any(type(event_id) is not int for event_id in candidate_ids):
            raise ValueError("runtime compute candidates must be integer event IDs")
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("duplicate runtime compute candidates")
        unknown = set(candidate_ids) - self.events.keys()
        if unknown:
            raise ValueError(
                f"rank {self.rank}: candidates are not local COMPUTE events: {sorted(unknown)}"
            )
        tasks = [
            Task(event=Event.from_dict(self.events[event_id].to_dict()))
            for event_id in candidate_ids
        ]
        index = self.select(tasks)
        return candidate_ids[index]


def create_selector(
    policy_name: str, events_path: str | Path, rank: int
) -> ComputeSelector:
    """Factory called once per rank by the embedded Python C API."""
    return ComputeSelector(policy_name, events_path, rank)
