from typing import override

from schedulers.network import NetworkTask
from schedulers.prio_heap_on_fifo import PrioHeapOnFIFO
from schedulers.task import Task, TaskList


class SJF_W_Aging(PrioHeapOnFIFO):
    @override
    def admit(self, tasks: TaskList):
        if isinstance(tasks, Task):
            tasks = [tasks]

        for t in tasks:
            assert isinstance(
                t, NetworkTask
            )  # force this to be a NetworkTask. This scheduler only operates on Network Tasks
            if t.waiting_ns is None:
                raise ValueError("This policy requires network queue timestamps")

            t.priority = t.estimated_cost

        super().admit(tasks)
