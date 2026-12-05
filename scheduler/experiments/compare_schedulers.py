"""Compare independent compute/network policy pairs on shared workload inputs."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from astra.configuration import load_config
from astra.run import BINARIES
from compare_results import comparison_warnings, load_run, print_report, save_chart
from plot_timeline import save_gantt
from schedulers.discovery import discover_schedulers

EXPERIMENTS = {
    "h100": ("policy-demo", "h100_sxm_pair"),
}
WORKLOADS = (
    "prefill-decode",
    "prefill-decode-many",
    "disaggregated-prefill-decode",
    "speculative",
    "policy-demo",
)
MANAGED_OPTIONS = {
    "--policy",
    "--network-policy",
    "--output-dir",
    "--backend",
    "--config-dir",
    "--workload",
    "--list-policies",
    "--list-configs",
    "--timeout",
    "--help",
    "-h",
}


def run_experiment(
    experiment: str = "h100",
    *,
    workload: str | None = None,
    config_dir: str | None = None,
    backend: str = "congestion-aware",
    output_dir: Path | None = None,
    timeout: float = 120,
    runner_args: list[str] | None = None,
    compute_policies: list[str] | None = None,
    network_policies: list[str] | None = None,
) -> Path:
    """Run the Cartesian product, failing before comparison if any run fails."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a finite positive number")
    if backend not in BINARIES:
        raise ValueError(f"unknown backend: {backend}")
    extra = list(runner_args or [])
    for argument in extra:
        option = argument.split("=", 1)[0]
        if option in MANAGED_OPTIONS or (
            option.startswith("--")
            and any(managed.startswith(option) for managed in MANAGED_OPTIONS)
        ):
            raise ValueError(
                f"{argument}: managed experiment options cannot be forwarded after --"
            )
    default_workload, default_config = EXPERIMENTS[experiment]
    workload = workload or default_workload
    config_dir = config_dir or default_config
    policies = discover_schedulers()
    if not policies:
        raise ValueError("no schedulers discovered")

    def select(requested, allowed, axis):
        names = list(dict.fromkeys(requested)) if requested is not None else None
        if names is not None and (
            not names or any(name not in allowed for name in names)
        ):
            raise ValueError(
                f"invalid {axis} policies; choose from {', '.join(sorted(allowed))}"
            )
        return names

    compute_names = select(compute_policies, {*policies, "none"}, "compute")
    if compute_names is None:
        compute_names = sorted(policies, key=lambda name: (name != "fifo", name))
    network_names = select(network_policies, set(policies), "network")
    if network_names is None:
        network_names = ["fifo"]
    if backend != "congestion-aware" and any(name != "fifo" for name in network_names):
        raise ValueError(
            "non-FIFO network policies require the congestion-aware backend"
        )
    pairs = [
        (compute, network) for compute in compute_names for network in network_names
    ]
    names = [f"compute-{compute}__network-{network}" for compute, network in pairs]

    # Validate and snapshot metadata before creating any output directory.
    config = load_config(config_dir, backend=backend)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    output = (
        output_dir or Path("results/raw") / f"{stamp}-{experiment}-all-policies"
    ).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running",
        "experiment": experiment,
        "workload": workload,
        "backend": backend,
        "hardware": config.summary(),
        "runner_args": extra,
        "timeout_seconds": timeout,
        "compute_policies": compute_names,
        "network_policies": network_names,
        "policies": names,
        "policy_pairs": [
            {"label": name, "scheduling_policy": compute, "network_policy": network}
            for name, (compute, network) in zip(names, pairs)
        ],
        "completed_policies": [],
        "run_metadata": {},
        "runs": {name: str(output / name) for name in names},
        "chart": str(output / "comparison.png"),
        "gantt": str(output / "gantt.png"),
    }
    manifest_path = output / "batch.json"

    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    save_manifest()
    print(
        f"Running policies: {', '.join(names)}; batch artifacts: {output}", flush=True
    )
    try:
        # All children use the same validated config snapshot, even if the source
        # is edited while this batch runs. Individual runs save their own copies.
        snapshot = output / "_config" / config.directory.name
        snapshot.mkdir(parents=True)
        config.write_to(snapshot)
        runs = []
        for name, (compute, network) in zip(names, pairs):
            manifest["current_policy"] = name
            save_manifest()
            command = [
                sys.executable,
                "-m",
                "astra.run",
                "--workload",
                workload,
                "--config-dir",
                str(snapshot),
                "--backend",
                backend,
                "--policy",
                compute,
                "--network-policy",
                network,
                "--output-dir",
                str(output / name),
                "--timeout",
                str(timeout),
                *extra,
            ]
            result = subprocess.run(command, check=False, timeout=timeout + 15)
            if result.returncode:
                raise RuntimeError(
                    f"policy {name!r} failed (exit {result.returncode}); "
                    f"inspect {output / name}; no comparison chart generated"
                )
            run = load_run(output / name)
            if run.summary.get("scheduling_policy") != compute:
                raise ValueError(
                    f"policy {name!r}: summary does not match requested compute scheduler"
                )
            if run.summary.get("network_policy") != network:
                raise ValueError(
                    f"policy {name!r}: summary does not match requested network scheduler"
                )
            runs.append(run)
            manifest["run_metadata"][name] = {
                field: run.summary.get(field)
                for field in (
                    "scheduling_policy",
                    "network_policy",
                    "compute_scheduler_implementation",
                    "network_scheduler_implementation",
                )
            }
            manifest["run_metadata"][name]["compute_scheduling_mode"] = run.events.get(
                "parameters", {}
            ).get("compute_scheduling_mode")
            manifest["completed_policies"].append(name)
            save_manifest()
        warnings = comparison_warnings(runs)
        print_report(runs, warnings)
        save_chart(runs, output / "comparison.png", warnings)
        save_gantt([run.directory for run in runs], output / "gantt.png")
        manifest["comparison_warnings"] = warnings
        manifest["status"] = "completed"
        manifest.pop("current_policy", None)
        print(f"\nComparison chart: {output / 'comparison.png'}", flush=True)
        print(f"Gantt chart: {output / 'gantt.png'}", flush=True)
        return output
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        raise
    finally:
        save_manifest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=EXPERIMENTS, default="h100")
    parser.add_argument(
        "--workload", choices=WORKLOADS, help="Override the experiment workload"
    )
    parser.add_argument(
        "--config-dir", help="Override the experiment hardware preset/directory"
    )
    parser.add_argument("--backend", choices=BINARIES, default="congestion-aware")
    parser.add_argument(
        "--compute-policies",
        nargs="+",
        help="Compute policies (default: all discovered); none uses native compute",
    )
    parser.add_argument(
        "--network-policies",
        nargs="+",
        help="Network policies (default: fifo); none is not a network policy",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="New batch directory; default is timestamped"
    )
    parser.add_argument(
        "--timeout", type=float, default=120, help="Per-policy ASTRA timeout in seconds"
    )
    parser.add_argument(
        "runner_args",
        nargs=argparse.REMAINDER,
        help="Shared workload arguments, following -- (e.g. -- --decode-tokens 8)",
    )
    args = parser.parse_args()
    extra = args.runner_args
    if extra and extra[0] == "--":
        extra = extra[1:]
    try:
        run_experiment(
            args.experiment,
            workload=args.workload,
            config_dir=args.config_dir,
            backend=args.backend,
            output_dir=args.output_dir,
            timeout=args.timeout,
            runner_args=extra,
            compute_policies=args.compute_policies,
            network_policies=args.network_policies,
        )
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
