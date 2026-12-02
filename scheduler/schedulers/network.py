"""Adapt existing schedulers to link-local ready-queue snapshots.

Keep one adapter per link, but each choose() constructs a fresh scheduler and
fresh tasks, as in the multi-rank planner's ready-set selection. Unselected tasks
are discarded; the caller owns the queue and supplies its current contents on
every call. This contract is not suitable for stateful runtime policies that
need history across selections.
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

    def __lt__(self, other: Task) -> bool:
        if isinstance(other, NetworkTask) and self.priority == other.priority:
            return self.queue_index < other.queue_index
        return super().__lt__(other)


class NetworkPolicy:
    def __init__(self, factory: Callable[[], "Scheduler"]):
        self._factory = factory

    def choose(self, sizes: tuple[int, ...] | list[int]) -> int:
        """Return an index into a nonempty snapshot of positive byte counts."""
        if not isinstance(sizes, (tuple, list)) or not sizes:
            raise ValueError(
                "sizes must be a nonempty tuple or list of positive integers"
            )
        if any(type(size) is not int or size <= 0 for size in sizes):
            raise ValueError("sizes must contain only positive integers")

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
