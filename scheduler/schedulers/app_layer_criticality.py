from typing import override

from schedulers.prio_heap_on_fifo import PrioHeapOnFIFO
from schedulers.task import TaskList


class AppLayerCriticality(PrioHeapOnFIFO):
    """A scheduler that uses MLQ scheduling with 2 queues:
    prio (determined by an app-layer QoS call, in this case prioritizing decode over prefill phases)
    and non-prio (default)"""

    @override
    def admit(self, tasks: TaskList):
        if not isinstance(tasks, list):
            tasks = [tasks]

        for task in tasks:
            if task.priority is None:
                if task.event.phase == "decode":
                    task.priority = 2
                elif (
                    task.event.phase == "prefill"
                ):  # leave room for one priority level above each phase
                    task.priority = 4
            super().admit(task)
