import dataclasses

from speculative import Event

type TaskList = Task | list[Task]


@dataclasses.dataclass
class Task:
    event: Event
    preemptible: bool = False  # unused
    priority: int | None = None
    finished: bool = False

    @property
    def estimated_cost(self) -> int | None:
        """Use compute duration as the scheduling cost."""
        return self.event.duration_us

    def __lt__(self, other: "Task") -> bool:
        if self.priority is not None and other.priority is not None:  # noqa: SIM102
            if self.priority < other.priority:
                return True

        return False
