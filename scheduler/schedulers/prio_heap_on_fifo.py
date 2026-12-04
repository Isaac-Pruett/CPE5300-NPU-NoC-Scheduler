import heapq
from typing import override

from schedulers.scheduler import Scheduler
from schedulers.task import Task, TaskList


class PrioHeapOnFIFO(Scheduler):
    discoverable = False

    @override
    def __init__(self):
        super().__init__()
        self.prio_queue: list[tuple[int | None, int, Task]] = []
        self._admission_counter = 0

    @override
    def admit(self, tasks: TaskList):
        if isinstance(tasks, Task):
            tasks = [tasks]

        for task in tasks:
            if task.priority is not None:
                heapq.heappush(
                    self.prio_queue,
                    (
                        task.priority,
                        self._admission_counter,
                        task,
                    ),  # ** use a tuple so that equal priority has FIFO tiebreaking from lexographic ordering in the tuple **
                )
                self._admission_counter += 1
            else:
                self.queue.append(task)

    def next(self) -> Task:
        if self.prio_queue:
            _, _, task = heapq.heappop(self.prio_queue)
            return task

        return self.queue.pop(0)
