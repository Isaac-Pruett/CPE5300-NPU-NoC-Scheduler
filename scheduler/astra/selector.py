# AI-generated parent class for ./compute_policy.py and ./network_policy.py
# -- used as a wrapper and adapter around a scheduler for the C++ FFI to interoperate with

"""Shared scheduler discovery and validation for ready-task snapshots."""

from schedulers.discovery import discover_schedulers
from schedulers.task import Task


class Selector:
    resource = "task"

    def __init__(self, policy_name: str):
        policies = discover_schedulers()
        if policy_name not in policies:
            raise ValueError(f"unknown runtime {self.resource} policy {policy_name!r}")
        self.policy_factory = policies[policy_name]

    def select(self, tasks: list[Task]) -> int:
        """Run a fresh policy and return the selected task's original list index."""
        if not tasks:
            raise ValueError(f"runtime {self.resource} selection requires candidates")
        # Retain the input order and IDs even if the policy mutates its admission list.
        candidates = tuple(tasks)
        event_ids = [task.event.event_id for task in candidates]
        policy = self.policy_factory()
        policy.admit(list(candidates))
        selected = policy.next()
        index = next((i for i, task in enumerate(candidates) if task is selected), None)
        if not isinstance(selected, Task) or index is None:
            raise ValueError(
                f"runtime {self.resource} policy must return an admitted candidate Task"
            )
        if (
            type(selected.event.event_id) is not int
            or selected.event.event_id != event_ids[index]
        ):
            raise ValueError(
                f"runtime {self.resource} policy changed the selected event ID"
            )
        if selected.preemptible or selected.finished:
            raise ValueError(
                f"runtime {self.resource} selection must be nonpreemptive and unfinished"
            )
        return index
