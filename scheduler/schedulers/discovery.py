"""Discover trusted, local scheduler implementations without a central registry."""

import importlib
import inspect
import pkgutil
import re
from collections.abc import Callable

from schedulers.scheduler import Scheduler
from schedulers.task import Task
from speculative import Event, EventType


def discover_schedulers(package_name: str = "schedulers") -> dict[str, type[Scheduler]]:
    """Load concrete policies from public modules directly inside a package.

    Discovery imports Python modules: only trusted project code belongs here.
    Class-local opt-outs and names deliberately do not propagate to subclasses.
    No policy is instantiated during discovery.
    """
    try:
        package = importlib.import_module(package_name)
    except Exception as exc:
        raise ValueError(
            f"cannot import scheduler package {package_name}: {exc}"
        ) from exc
    policies: dict[str, type[Scheduler]] = {}
    modules = sorted(pkgutil.iter_modules(package.__path__), key=lambda item: item.name)
    for info in modules:
        if info.ispkg or info.name.startswith("_"):
            continue
        module_name = f"{package_name}.{info.name}"
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            raise ValueError(
                f"cannot import scheduler module {module_name}: {exc}"
            ) from exc
        # A class may have multiple aliases in its defining module.
        seen = set()
        for _, candidate in inspect.getmembers(module, inspect.isclass):
            if candidate in seen:
                continue
            seen.add(candidate)
            if (
                candidate is Scheduler
                or candidate.__module__ != module_name
                or not issubclass(candidate, Scheduler)
                or inspect.isabstract(candidate)
                or not candidate.__dict__.get("discoverable", True)
            ):
                continue
            name = candidate.__dict__.get("policy_name", info.name.replace("_", "-"))
            if not isinstance(name, str) or not re.fullmatch(
                r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", name
            ):
                raise ValueError(
                    f"{module_name}.{candidate.__name__}: invalid policy name {name!r}"
                )
            if name == "none":
                raise ValueError(
                    f"{module_name}.{candidate.__name__}: policy name 'none' is reserved"
                )
            if name in policies:
                previous = policies[name]
                raise ValueError(
                    f"duplicate policy name {name!r}: {previous.__module__}.{previous.__name__} "
                    f"and {module_name}.{candidate.__name__}; set a unique policy_name"
                )
            try:
                inspect.signature(candidate).bind()
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{module_name}.{candidate.__name__}: scheduler constructor must accept no arguments"
                ) from exc
            policies[name] = candidate
    return dict(sorted(policies.items()))


class SchedulerAdapter:
    """Adapt link queues to existing schedulers using fresh ready-set snapshots.

    The caller retains transfers and enqueue timestamps. NetworkTask stays in
    schedulers.network until its task definition and policy imports are moved;
    only that type is reused, not the old NetworkPolicy adapter.
    """

    def __init__(self, factory: Callable[[], Scheduler]):
        self._factory = factory

    def choose(
        self,
        sizes: tuple[int, ...] | list[int],
        enqueued_at_ns: tuple[int, ...] | list[int] | None = None,
        now_ns: int | None = None,
    ) -> int:
        """Return a queue index, preserving integer simulated-ns timing."""
        if not isinstance(sizes, (tuple, list)) or not sizes:
            raise ValueError(
                "sizes must be a nonempty tuple or list of positive integers"
            )
        if any(type(size) is not int or size <= 0 for size in sizes):
            raise ValueError("sizes must contain only positive integers")

        if enqueued_at_ns is not None or now_ns is not None:
            if enqueued_at_ns is None or now_ns is None:
                raise ValueError("enqueued_at_ns and now_ns must be supplied together")
            if len(enqueued_at_ns) != len(sizes):
                raise ValueError("enqueued_at_ns must match the length of sizes")
            if type(now_ns) is not int or not 0 <= now_ns <= 2**64 - 1:
                raise ValueError("now_ns must be an unsigned 64-bit integer")
            if any(
                type(timestamp) is not int or not 0 <= timestamp <= now_ns
                for timestamp in enqueued_at_ns
            ):
                raise ValueError(
                    "enqueue timestamps must be integers between zero and now_ns"
                )

        tasks = tuple(
            Task(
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
                now_ns=now_ns,
                enqueued_at_ns=(
                    None if enqueued_at_ns is None else enqueued_at_ns[index]
                ),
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


def create_policy(name: str) -> SchedulerAdapter:
    """Build a link-queue adapter for a discovered Python scheduler."""
    policies = discover_schedulers()
    if not isinstance(name, str) or name not in policies:
        raise ValueError(f"unknown network scheduler policy: {name!r}")
    return SchedulerAdapter(policies[name])
