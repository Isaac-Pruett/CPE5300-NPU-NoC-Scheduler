"""Exploratory network-policy sweep with fixed FIFO compute and request metrics.

All cases use seven independent request chains and four decode steps. These are
synthetic stress tests, not calibrated model latencies. Every attempted case is
retained; the sweep is not a statistical or exhaustive policy evaluation.
"""

import argparse
import csv
import json
import math
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from astra.configuration import load_config
from astra.request_metrics import request_metrics
from speculative.event_model import EventTrace

POLICIES = ("fifo", "sjf", "app-layer-criticality")
MIB = 1024 * 1024
CASES = [
    {
        "name": f"{pattern}-interval-{interval}",
        "request_interval_us": interval,
        "prefill_bytes": prefill,
        "decode_bytes": decode,
        "prefill_compute_us": prefill_compute,
        "decode_compute_us": decode_compute,
    }
    for pattern, prefill, decode, prefill_compute, decode_compute, intervals in (
        ("small-decode", 64 * MIB, MIB // 4, 1000, 100, (0, 250, 1000)),
        ("large-decode", MIB // 4, 64 * MIB, 1000, 100, (250, 1000, 2000)),
        ("fast-compute-large-decode", MIB // 4, 64 * MIB, 10, 10, (250, 500, 1000)),
        ("equal-size", 8 * MIB, 8 * MIB, 100, 10, (50, 250, 500)),
    )
    for interval in intervals
]


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def plot_results(results, output):
    import matplotlib.pyplot as plt

    names = list(dict.fromkeys(row["case"] for row in results))
    figure, axes = plt.subplots(3, 1, figsize=(15, 13), sharex=True)
    for axis, (field, title) in zip(
        axes,
        (
            ("mean_flow_us", "Mean request flow time (release to final feedback)"),
            (
                "mean_prefill_feedback_latency_us",
                "Mean prefill-feedback latency (synthetic proxy)",
            ),
            (
                "mean_decode_span_us",
                "Mean decode span (prefill feedback to final feedback)",
            ),
        ),
    ):
        for i, policy in enumerate(POLICIES):
            values = [
                next(
                    row[field]
                    for row in results
                    if row["case"] == name and row["network_policy"] == policy
                )
                / 1000
                for name in names
            ]
            axis.bar(
                [x + (i - 1) * 0.25 for x in range(len(names))],
                values,
                width=0.25,
                label=policy,
            )
        axis.set_ylabel("Simulated ms")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend()
    axes[-1].set_xticks(range(len(names)), names, rotation=40, ha="right")
    figure.suptitle("Shared-switch latency sweep — compute policy fixed to FIFO")
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def run_sweep(output, cases, timeout):
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    # Snapshot once so all cases use exactly the same fabric and system inputs.
    config = load_config("switch_8rank", num_ranks=8)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / "_config"
    snapshot.mkdir()
    config.write_to(snapshot)
    manifest = {
        "status": "running",
        "workload": "prefill-decode-many",
        "compute_policy": "fifo",
        "network_policies": list(POLICIES),
        "requests": 7,
        "decode_tokens": 4,
        "hardware": config.summary(),
        "cases": cases,
        "completed": [],
        "limitations": [
            "Exploratory deterministic sweep, not hardware measurements or a statistical trial.",
            "Prefill feedback is a synthetic milestone, not measured model TTFT.",
            "Event callbacks do not expose individual link-queue wait times.",
        ],
    }
    results = []
    request_rows = []
    save_json(output / "study.json", manifest)
    try:
        for case in cases:
            directory = output / case["name"]
            directory.mkdir()
            baseline = None
            for policy in POLICIES:
                run = directory / policy
                command = [
                    sys.executable,
                    "-m",
                    "astra.run",
                    "--workload",
                    "prefill-decode-many",
                    "--config-dir",
                    str(snapshot),
                    "--policy",
                    "fifo",
                    "--network-policy",
                    policy,
                    "--requests-num",
                    "7",
                    "--decode-tokens",
                    "4",
                    "--timeout",
                    str(timeout),
                    "--output-dir",
                    str(run),
                ]
                for key, value in case.items():
                    if key != "name":
                        command.extend(["--" + key.replace("_", "-"), str(value)])
                log = directory / f"{policy}.runner.log"
                with log.open("w") as stream:
                    completed = subprocess.run(
                        command,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        timeout=timeout + 30,
                        check=False,
                    )
                if completed.returncode:
                    raise RuntimeError(f"{case['name']}/{policy} failed; inspect {log}")
                summary = json.loads((run / "summary.json").read_text())
                if summary["status"] != "completed":
                    raise RuntimeError(f"Incomplete run: {run}")
                with (run / "event_timing.csv").open(newline="") as stream:
                    timings = list(csv.DictReader(stream))
                metrics = request_metrics(
                    timings, EventTrace.read_json(run / "events.json")
                )
                save_json(run / "request_metrics.json", metrics)
                if baseline is None:
                    baseline = metrics
                baseline_requests = {
                    row["request_id"]: row for row in baseline["requests"]
                }
                for request in metrics["requests"]:
                    request_rows.append(
                        {"case": case["name"], "network_policy": policy, **request}
                    )
                row = {
                    "case": case["name"],
                    "network_policy": policy,
                    **{
                        key: value
                        for key, value in metrics.items()
                        if key != "requests"
                    },
                    "makespan_us": max(
                        rank["cycles"] for rank in summary["ranks"].values()
                    )
                    * summary["event_timing"]["clock_period_ns"]
                    / 1000,
                    "mean_flow_change_vs_fifo_pct": 100
                    * (metrics["mean_flow_us"] / baseline["mean_flow_us"] - 1),
                    "requests_faster_than_fifo": sum(
                        request["flow_us"]
                        < baseline_requests[request["request_id"]]["flow_us"] - 1e-6
                        for request in metrics["requests"]
                    ),
                    "requests_slower_than_fifo": sum(
                        request["flow_us"]
                        > baseline_requests[request["request_id"]]["flow_us"] + 1e-6
                        for request in metrics["requests"]
                    ),
                }
                results.append(row)
                manifest["completed"].append(f"{case['name']}/{policy}")
                save_json(output / "study.json", manifest)
                save_json(output / "results.json", results)
                print(
                    f"{case['name']:40} {policy:23} "
                    f"flow={metrics['mean_flow_us'] / 1000:9.3f} ms "
                    f"change={row['mean_flow_change_vs_fifo_pct']:+7.2f}%",
                    flush=True,
                )
        for filename, rows in (
            ("summary.csv", results),
            ("requests.csv", request_rows),
        ):
            with (output / filename).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        plot_results(results, output / "latency_comparison.png")
        manifest["status"] = "completed"
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = str(error)
        raise
    finally:
        save_json(output / "study.json", manifest)
    print(f"Study artifacts: {output}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cases", nargs="+", choices=[case["name"] for case in CASES])
    parser.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args()
    selected = [
        case for case in CASES if args.cases is None or case["name"] in args.cases
    ]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    output = args.output_dir or Path("results/raw") / f"{stamp}-request-latency-study"
    run_sweep(output, selected, args.timeout)


if __name__ == "__main__":
    main()
