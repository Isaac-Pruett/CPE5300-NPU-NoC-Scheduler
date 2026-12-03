from typing import override

from schedulers.prio_heap_on_fifo import PrioHeapOnFIFO
from schedulers.task import Task, TaskList

AGING_INTERVAL_NS = 1_000
AGING_BYTES_PER_INTERVAL = 10


class SJF_W_Aging(PrioHeapOnFIFO):
    @override
    def admit(self, tasks: TaskList):
        if isinstance(tasks, Task):
            tasks = [tasks]

        for t in tasks:
            # force this to be a NetworkTask. This scheduler only operates on Network Tasks.

            age = (
                0
                if (t.enqueued_at_ns is None or t.now_ns is None)
                else (t.now_ns - t.enqueued_at_ns)
                // AGING_INTERVAL_NS  # scale to aging interval
            )

            t.priority = (t.estimated_cost or 0) - (
                age * AGING_BYTES_PER_INTERVAL
            )  # scale to bytes

        super().admit(tasks)
