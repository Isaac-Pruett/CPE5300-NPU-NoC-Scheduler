# AI-generated. Read ./selector.py first. Dispatches the scheduler according to network needs.

"""Live analytical link queue adapter (runtime-network-policy-v1).

create_selector(policy).choose([(bytes, phase), ...]) returns a zero-based queue
index. C++ supplies only waiting chunks in FIFO enqueue order, never the active
transfer. Each decision creates a fresh discovered scheduler and fresh Task(Event)
objects. duration_us is a private scheduling-cost surrogate for transfer bytes;
it is never a simulated duration. Phase comes from the original Chakra SEND via
sim_request and Chunk, not a tag heuristic or an events.json sidecar.

ASTRA_NETWORK_POLICY defaults to native fifo (no Python needed). Other policies
require ASTRA_SCHEDULER_PATH, the directory containing astra/ and schedulers/.
This protocol is independent of ASTRA_COMPUTE_POLICY and does not advance time.
Errors are fatal in the embedding; there is no silent FIFO fallback.
"""

from astra.selector import Selector
from schedulers.task import Task
from speculative.event_model import Event, EventType


class NetworkSelector(Selector):
    resource = "network"

    def choose(self, candidates: list[tuple[int, str]]) -> int:
        """Return an index into exactly this FIFO-ordered ready snapshot."""
        if not candidates:
            raise ValueError("runtime network selection requires candidates")
        tasks = []
        for index, candidate in enumerate(candidates):
            if not isinstance(candidate, (tuple, list)) or len(candidate) != 2:
                raise ValueError("network candidates must be (bytes, phase) pairs")
            size, phase = candidate
            if type(size) is not int or not 0 < size < 2**64:
                raise ValueError("network transfer bytes must be a positive uint64")
            if phase not in (None, "", "prefill", "decode"):
                raise ValueError(f"invalid network transfer phase {phase!r}")
            tasks.append(
                Task(
                    event=Event(
                        event_id=index,
                        event_type=EventType.SEND,
                        rank=0,
                        name=f"queued-transfer-{index}",
                        src=0,
                        dst=1,
                        bytes=size,
                        duration_us=size,
                        tag=str(index),
                        phase=phase or None,
                    )
                )
            )
        return self.select(tasks)


def create_selector(policy_name: str) -> NetworkSelector:
    """Factory called by the shared, single-threaded embedded interpreter."""
    return NetworkSelector(policy_name)
