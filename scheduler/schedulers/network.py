"""Adapt existing schedulers to link-local ready-queue snapshots.

Keep one adapter per link, but each choose() constructs a fresh scheduler and
fresh tasks, as in the multi-rank planner's ready-set selection. Unselected tasks
are discarded; the caller owns the queue and supplies its current contents on
every call. This contract is not suitable for stateful runtime policies that
need history across selections. Time-based aging can use enqueue timestamps
retained by the link and the simulated clock supplied with each snapshot.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from schedulers.task import Task
from speculative import Event, EventType

if TYPE_CHECKING:
    from schedulers.scheduler import Scheduler


@dataclass
class NetworkTask(Task):
    queue_index: int = 0
    enqueued_at_ns: int | None = None
    now_ns: int | None = None

    @property
    def waiting_ns(self) -> int | None:
        """Time spent waiting at this link, not total end-to-end network time."""
        if self.enqueued_at_ns is None or self.now_ns is None:
            return None
        return self.now_ns - self.enqueued_at_ns

    def __lt__(self, other: Task) -> bool:
        if isinstance(other, NetworkTask) and self.priority == other.priority:
            return self.queue_index < other.queue_index
        return super().__lt__(other)


class NetworkPolicy:
    def __init__(self, factory: Callable[[], "Scheduler"]):
        self._factory = factory

    def choose(
        self,
        sizes: tuple[int, ...] | list[int],
        enqueued_at_ns: tuple[int, ...] | list[int] | None = None,
        now_ns: int | None = None,
    ) -> int:
        """Select from a queue snapshot, optionally with simulated-ns timing.

        The caller preserves each enqueue timestamp across snapshots. Sizes-only
        callers leave timing unavailable rather than fabricating zero age.
        """
        if not isinstance(sizes, (tuple, list)) or not sizes:
            raise ValueError(
                "sizes must be a nonempty tuple or list of positive integers"
            )
        if any(type(size) is not int or size <= 0 for size in sizes):
            raise ValueError("sizes must contain only positive integers")

        if enqueued_at_ns is not None or now_ns is not None:
            if enqueued_at_ns is None or now_ns is None:
                raise ValueError("enqueued_at_ns and now_ns must be supplied together")
            if not isinstance(enqueued_at_ns, (tuple, list)):
                raise ValueError("enqueued_at_ns must be a tuple or list")
            if len(enqueued_at_ns) != len(sizes):
                raise ValueError("enqueued_at_ns must match the length of sizes")
            if type(now_ns) is not int or not 0 <= now_ns <= 2**64 - 1:
                raise ValueError("now_ns must be an unsigned 64-bit integer")
            if any(
                type(timestamp) is not int or not 0 <= timestamp <= now_ns
                for timestamp in enqueued_at_ns
            ):
                raise ValueError(
                    "enqueue timestamps must be integers between zero and now_ns"
                )

        tasks = tuple(
            NetworkTask(
                event=Event(
                    event_id=index,
                    event_type=EventType.SEND,
                    rank=0,
                    name=f"network-{index}",
                    src=0,
                    dst=1,
                    bytes=size,
                    tag=f"network-{index}",
                    duration_us=None,
                ),
                scheduling_cost=size,
                queue_index=index,
                enqueued_at_ns=(
                    None if enqueued_at_ns is None else enqueued_at_ns[index]
                ),
                now_ns=now_ns,
            )
            for index, size in enumerate(sizes)
        )
        scheduler = self._factory()
        scheduler.admit(list(tasks))
        selected = scheduler.next()
        for index, task in enumerate(tasks):
            if selected is task:
                return index
        raise ValueError("scheduler selected an object outside the admitted snapshot")


def create_policy(name: str) -> NetworkPolicy:
    """Discover a trusted local policy without triggering discovery on import."""
    from schedulers.discovery import discover_schedulers

    policies = discover_schedulers()
    if not isinstance(name, str) or name not in policies:
        raise ValueError(f"unknown network scheduler policy: {name!r}")
    return NetworkPolicy(policies[name])
