# AI-assisted
"""Generate a workload, convert it, and run ASTRA-sim in one container."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from astra.configuration import available_configs, load_config
from astra.event_timing import PREFIX, write_event_timings
from astra.planning import plan_single_processor
from plot_timeline import save_gantt
from schedulers.discovery import discover_schedulers
from schedulers.scheduler import Scheduler
from schedulers.task import Task
from speculative.event_model import EventTrace, EventType
from speculative.speculative_decode import build_speculative_iteration
from workloads.disaggregated_prefill_decode import build_disaggregated_4p4d
from workloads.policy_demo import build_policy_demo
from workloads.prefill_decode import add_workload_arguments, build_prefill_decode
from workloads.prefill_decode_many import build_prefill_decode_many

BINARIES = {
    "congestion-aware": "AstraSim_Analytical_Congestion_Aware",
    "congestion-unaware": "AstraSim_Analytical_Congestion_Unaware",
}


# AI-generated function.
def apply_schedule(
    trace: EventTrace,
    policy_factory: Callable[[], Scheduler],
) -> EventTrace:
    """Return an offline, non-preemptive compute schedule, one resource per rank.

    One-rank compute traces use a persistent release-aware policy and a planning
    clock based on known durations. Network DAGs retain symbolic traversal and
    fresh ready-set snapshots. Neither path marks Task.finished as executed.
    """
    if trace.num_ranks == 1 and all(
        event.event_type is EventType.COMPUTE for event in trace.events
    ):
        return plan_single_processor(trace, policy_factory)
    if any(event.arrival_us for event in trace.events):
        raise ValueError(
            "arrival-aware scheduling currently supports only single-rank compute workloads"
        )
    scheduled = EventTrace.from_dict(trace.to_dict())
    by_id = {event.event_id: event for event in scheduled.events}
    dependencies = {
        event.event_id: set(event.dependencies) for event in scheduled.events
    }
    sends = {}
    for event in scheduled.events:
        if event.event_type is EventType.SEND:
            key = (event.src, event.dst, event.tag, event.bytes)
            if key in sends:
                raise ValueError(
                    "offline scheduling requires unique communication tags per pair"
                )
            sends[key] = event.event_id
    for event in scheduled.events:
        if event.event_type is EventType.RECV:
            dependencies[event.event_id].add(
                sends[(event.src, event.dst, event.tag, event.bytes)]
            )

    pending = set(by_id)
    placed: set[int] = set()
    previous_compute: dict[int, int] = {}
    order: dict[str, list[int]] = {str(rank): [] for rank in range(trace.num_ranks)}
    while pending:
        # Communication advances the symbolic DAG without occupying compute.
        ready_communication = [
            event_id
            for event_id in sorted(pending)
            if by_id[event_id].event_type is not EventType.COMPUTE
            and dependencies[event_id] <= placed
        ]
        if ready_communication:
            pending.difference_update(ready_communication)
            placed.update(ready_communication)
            continue

        progressed = False
        for rank in range(trace.num_ranks):
            ready = [
                by_id[event_id]
                for event_id in sorted(pending)
                if by_id[event_id].event_type is EventType.COMPUTE
                and by_id[event_id].rank == rank
                and dependencies[event_id] <= placed
            ]
            if not ready:
                continue
            policy = policy_factory()
            tasks = [Task(event=event) for event in ready]
            policy.admit(tasks)
            selected = policy.next()
            if not any(selected is task for task in tasks):
                raise ValueError(
                    "scheduler must return one of its admitted ready tasks"
                )
            event = selected.event
            previous = previous_compute.get(rank)
            if previous is not None and previous not in event.dependencies:
                event.dependencies.append(previous)
            previous_compute[rank] = event.event_id
            order[str(rank)].append(event.event_id)
            pending.remove(event.event_id)
            placed.add(event.event_id)
            progressed = True
        if not progressed:
            raise ValueError(
                f"communication/dependency deadlock in offline schedule; blocked events: {sorted(pending)}"
            )

    scheduled.parameters["compute_schedule"] = order
    scheduled.validate()
    return scheduled


def completed_ranks(output: str, num_ranks: int) -> dict[str, dict[str, int]]:
    """Require explicit completion from every rank, not just an exit code of 0."""
    ranks = {}
    for rank, cycles, exposed in re.findall(
        r"sys\[(\d+)\] finished, (\d+) cycles, exposed communication (\d+) cycles",
        output,
    ):
        ranks[rank] = {
            "cycles": int(cycles),
            "exposed_communication_cycles": int(exposed),
        }
    if set(ranks) != {str(rank) for rank in range(num_ranks)}:
        raise RuntimeError(
            "ASTRA-sim did not report completion for every rank; inspect simulator.log"
        )
    for rank, cycles in re.findall(r"sys\[(\d+)\], GPU time: (\d+)", output):
        if rank in ranks:
            ranks[rank]["compute_cycles"] = int(cycles)
    return ranks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    try:
        policies = discover_schedulers()
    except ValueError as exc:
        parser.error(str(exc))
    parser.add_argument(
        "--workload",
        choices=[
            "prefill-decode",
            "prefill-decode-many",
            "disaggregated-prefill-decode",
            "speculative",
            "policy-demo",
        ],
        default="prefill-decode",
    )
    parser.add_argument("--backend", choices=BINARIES, default="congestion-aware")
    parser.add_argument(
        "--config-dir",
        default="two_rank",
        help="Bundled hardware preset name or directory path (default: two_rank)",
    )
    parser.add_argument(
        "--list-configs",
        action="store_true",
        help="List bundled hardware presets and exit",
    )
    parser.add_argument(
        "--policy",
        choices=["none", *policies],
        default="fifo",
        help="Runtime non-preemptive compute selection per rank; none uses ASTRA's native order",
    )

    parser.add_argument(
        "--network-policy",
        choices=list(policies),
        default="fifo",
        help="Independent link-queue policy; non-FIFO requires congestion-aware",
    )
    parser.add_argument(
        "--list-policies",
        action="store_true",
        help="List automatically discovered schedulers and exit",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="New directory; existing runs are never overwritten",
    )
    parser.add_argument(
        "--timeout", type=float, default=120, help="Simulator timeout in seconds"
    )
    add_workload_arguments(parser)
    many_options = parser.add_argument_group("Many requests (prefill-decode-many only)")
    many_options.add_argument(
        "--requests-num",
        type=int,
        help="Request count (default: 3; requires count + 1 ranks)",
    )
    many_options.add_argument(
        "--request-interval-us",
        type=int,
        help="Request arrival interval (default: 100 us)",
    )
    parser.add_argument(
        "--development-case",
        action="store_true",
        help="Disaggregated workload: one layer, batch 1, prompt 16, one decode pass",
    )
    parser.add_argument(
        "--prefill-layer-compute-us",
        type=int,
        help="Disaggregated per-rank layer budget; required for study, development default 10 us",
    )
    parser.add_argument(
        "--decode-layer-compute-us",
        type=int,
        help="Disaggregated per-rank layer budget; required for study, development default 2 us",
    )
    parser.add_argument(
        "--chip-profile",
        type=str,
        help="Path to a roofline chip-profile JSON; derives layer compute from hardware "
        "instead of explicit durations (disaggregated workload only)",
    )
    parser.add_argument(
        "--prompt-len",
        type=int,
        help="Disaggregated study: prompt tokens per sequence (default 1024). "
        "Overrides the study default; ignored for --development-case.",
    )

    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--accepted-tokens", type=int, default=3)
    parser.add_argument("--draft-compute-us", type=int, default=100)
    parser.add_argument("--target-verify-us", type=int, default=500)

    args = parser.parse_args()
    if args.list_policies:
        print("none: preserve original workload dependencies")
        for name, policy in policies.items():
            print(f"{name}: {policy.__module__}.{policy.__name__}")
        return
    if args.list_configs:
        for directory in available_configs():
            try:
                config = load_config(directory, backend=args.backend)
            except ValueError as exc:
                parser.error(str(exc))
            print(f"{directory.name}: {config.num_ranks} ranks — {config.description}")
        return

    revision_file = Path("/opt/astra-sim-revision")
    revision = (
        revision_file.read_text().strip() if revision_file.exists() else "unknown"
    )

    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.backend == "congestion-unaware" and args.network_policy != "fifo":
        parser.error("non-FIFO --network-policy requires --backend congestion-aware")

    if args.workload != "disaggregated-prefill-decode" and (
        args.development_case
        or args.prefill_layer_compute_us is not None
        or args.decode_layer_compute_us is not None
        or args.chip_profile is not None
        or args.prompt_len is not None
    ):
        parser.error(
            "development-case, layer-compute, chip-profile, and prompt-len options "
            "require disaggregated-prefill-decode"
        )

    many_arguments = {
        name: getattr(args, name)
        for name in ("requests_num", "request_interval_us")
        if getattr(args, name) is not None
    }
    if many_arguments and args.workload != "prefill-decode-many":
        parser.error(
            "--requests-num and --request-interval-us require --workload prefill-decode-many"
        )

    if args.workload == "disaggregated-prefill-decode":
        if args.policy != "none":
            parser.error(
                "disaggregated-prefill-decode requires --policy none; "
                "the generator fixes per-rank compute ordering"
            )

        chip_profile = None
        prefill_us = args.prefill_layer_compute_us
        decode_us = args.decode_layer_compute_us
        if args.chip_profile is not None:
            if prefill_us is not None or decode_us is not None:
                parser.error(
                    "--chip-profile cannot be combined with explicit layer-compute options"
                )
            from workloads.disaggregated_prefill_decode import load_chip_profile

            try:
                chip_profile = load_chip_profile(args.chip_profile)
            except (OSError, ValueError) as exc:
                parser.error(f"--chip-profile: {exc}")
        elif args.development_case:
            prefill_us = 10 if prefill_us is None else prefill_us
            decode_us = 2 if decode_us is None else decode_us
        if args.development_case:
            study_prompt_len = 16
        else:
            study_prompt_len = args.prompt_len if args.prompt_len is not None else 1024
        try:
            trace = build_disaggregated_4p4d(
                num_layers=1 if args.development_case else 80,
                batch_size=1 if args.development_case else 4,
                prompt_len=study_prompt_len,
                decode_passes=1 if args.development_case else 15,
                prefill_layer_compute_us=prefill_us,
                decode_layer_compute_us=decode_us,
                chip_profile=chip_profile,
            )
        except ValueError as exc:
            parser.error(str(exc))
        trace.parameters["workload_case"] = (
            "development" if args.development_case else "study"
        )
    elif args.workload == "prefill-decode-many":
        try:
            trace = build_prefill_decode_many(
                decode_tokens=args.decode_tokens,
                prefill_compute_us=args.prefill_compute_us,
                decode_compute_us=args.decode_compute_us,
                prefill_bytes=args.prefill_bytes,
                decode_bytes=args.decode_bytes,
                **many_arguments,
            )
        except ValueError as exc:
            parser.error(str(exc))
    elif args.workload == "prefill-decode":
        trace = build_prefill_decode(
            args.decode_tokens,
            args.prefill_compute_us,
            args.decode_compute_us,
            args.prefill_bytes,
            args.decode_bytes,
        )

    elif args.workload == "policy-demo":
        trace = build_policy_demo()
    else:
        trace = build_speculative_iteration(
            args.k,
            args.accepted_tokens,
            args.draft_compute_us,
            args.target_verify_us,
        )
    trace.parameters["scheduling_policy"] = args.policy
    trace.parameters["compute_scheduling_mode"] = (
        "runtime" if args.policy != "none" else "native"
    )
    try:
        config = load_config(
            args.config_dir, num_ranks=trace.num_ranks, backend=args.backend
        )
    except ValueError as exc:
        parser.error(str(exc))
    binary = shutil.which(BINARIES[args.backend])
    if binary is None:
        parser.error(
            "ASTRA-sim binary missing. Run this command through docker compose."
        )
    required_capabilities = []
    if args.policy != "none":
        required_capabilities.append("runtime-compute-policy-v1")
    if args.network_policy != "fifo":
        required_capabilities.extend(
            ["runtime-network-policy-v1", "astra-transfer-phase-v1"]
        )
    missing = [name for name in required_capabilities if name not in revision]
    if missing:
        parser.error(
            f"ASTRA-sim is missing {', '.join(missing)}; "
            "rebuild with 'docker compose build'"
        )
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    output_dir = (
        args.output_dir
        or Path("results/raw") / f"{stamp}-{args.workload}-{args.backend}"
    ).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    trace.write_json(output_dir / "events.json")
    from tracegen.spec_to_chakra import convert_trace

    convert_trace(trace, output_dir / "workload")
    config.write_to(output_dir)

    command = [
        binary,
        f"--workload-configuration={output_dir / 'workload'}",
        f"--system-configuration={output_dir / 'system.json'}",
        f"--network-configuration={output_dir / 'network.yml'}",
        f"--remote-memory-configuration={output_dir / 'remote_memory.json'}",
    ]
    summary = {
        "status": "running",
        "workload": args.workload,
        "backend": args.backend,
        "timing_source": "synthetic",
        "parameters": trace.parameters,
        "scheduling_policy": args.policy,
        "network_policy": args.network_policy,
        "compute_scheduler_implementation": (
            "astra_ready_queue" if args.policy != "none" else "native"
        ),
        "network_scheduler_implementation": (
            "python" if args.network_policy != "fifo" else "native"
        ),
        "hardware": config.summary(),
        "astra_sim_revision": revision,
        "command": command,
    }

    summary_file = output_dir / "summary.json"

    def save_summary() -> None:
        summary_file.write_text(json.dumps(summary, indent=2) + "\n")

    save_summary()
    log = output_dir / "simulator.log"
    print(
        f"Running {args.workload} with {args.backend}, config {config.directory.name}; artifacts: {output_dir}",
        flush=True,
    )
    try:
        environment = dict(os.environ)
        environment["ASTRA_EVENT_TIMING_DIR"] = str(output_dir)
        environment["ASTRA_COMPUTE_POLICY"] = args.policy
        environment["ASTRA_NETWORK_POLICY"] = args.network_policy
        environment["ASTRA_SCHEDULER_PATH"] = str(Path(__file__).resolve().parents[1])
        environment["ASTRA_POLICY_EVENTS"] = str(output_dir / "events.json")

        with log.open("w") as stream:
            result = subprocess.run(
                command,
                cwd=output_dir,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
                check=False,
                env=environment,
            )
        output = log.read_text()
        print(
            "\n".join(
                line for line in output.splitlines() if not line.startswith(PREFIX)
            )
        )
        summary["returncode"] = result.returncode
        if result.returncode:
            raise RuntimeError(
                f"ASTRA-sim exited with {result.returncode}; inspect {log}"
            )
        summary["ranks"] = completed_ranks(output, trace.num_ranks)
        raw_timing_files = [
            output_dir / f"event_timing.rank{rank}.log"
            for rank in range(trace.num_ranks)
        ]
        if not all(path.is_file() for path in raw_timing_files):
            raise RuntimeError(
                "ASTRA event timing files missing; rebuild with 'docker compose build' for event-timing-v1"
            )
        timing_output = "\n".join(path.read_text() for path in raw_timing_files)
        summary["event_timing"], _ = write_event_timings(
            timing_output,
            trace,
            summary["ranks"],
            output_dir,
        )
        summary["event_timing"]["raw_files"] = [path.name for path in raw_timing_files]

        save_gantt([output_dir], output_dir / "gantt.png")
        summary["status"] = "completed"
    except Exception as exc:
        summary["status"] = "failed"
        summary["error"] = str(exc)
        raise
    finally:
        save_summary()
    print(f"Saved summary: {summary_file}")


if __name__ == "__main__":
    main()
