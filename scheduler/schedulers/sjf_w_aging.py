from typing import override

from schedulers.network import NetworkTask
from schedulers.prio_heap_on_fifo import PrioHeapOnFIFO
from schedulers.task import Task, TaskList

AGING_INTERVAL_NS = 1_000
AGING_BYTES_PER_INTERVAL = 100


class SJF_W_Aging(PrioHeapOnFIFO):
    @override
    def admit(self, tasks: TaskList):
        if isinstance(tasks, Task):
            tasks = [tasks]

        for t in tasks:
            # force this to be a NetworkTask. This scheduler only operates on Network Tasks.
            if not isinstance(t, NetworkTask):
                raise TypeError("This scheduler supports network tasks only")

            if t.waiting_ns is None:
                raise ValueError("This policy requires network queue timestamps")

            t.priority = (
                None
                if t.estimated_cost is None
                else t.estimated_cost
                - (t.waiting_ns // AGING_INTERVAL_NS) * AGING_BYTES_PER_INTERVAL
            )

        super().admit(tasks)
