from typing import override

from schedulers.prio_heap_on_fifo import PrioHeapOnFIFO
from schedulers.task import Task, TaskList


class LongestJobFirst(PrioHeapOnFIFO):
    @override
    def admit(self, tasks: TaskList):
        if isinstance(tasks, Task):
            tasks = [tasks]

        for task in tasks:
            cost = task.estimated_cost
            task.priority = -(cost or 0)

        super().admit(tasks)
