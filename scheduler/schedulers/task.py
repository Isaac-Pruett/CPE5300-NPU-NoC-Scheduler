import dataclasses

from speculative import Event

type TaskList = Task | list[Task]


# TODO fill in parameters and add other modes
@dataclasses.dataclass
class Task:
    event: Event
    preemptible: bool = False
    priority: int | None = None
    finished: bool = False
    scheduling_cost: int | None = None
    now_ns: int | None = None
    enqueued_at_ns: int | None = None

    @property
    def estimated_cost(self) -> int | None:
        """Use an explicit policy cost when supplied, otherwise event duration."""
        if self.scheduling_cost is not None:
            return self.scheduling_cost
        return self.event.duration_us

    def __lt__(self, other: "Task") -> bool:
        if self.priority is not None and other.priority is not None:  # noqa: SIM102
            if self.priority < other.priority:
                return True

        return False
