# AI-generated, used to make ./latency_tradeoffs.png
"""Compare saved latency results without rerunning simulations."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
POLICIES = ("fifo", "sjf", "app-layer-criticality")
METRICS = (
    ("mean_flow_us", "Mean request latency"),
    ("worst_flow_us", "Worst request latency"),
    ("makespan_us", "Makespan"),
)
assert json.loads((ROOT / "study.json").read_text())["status"] == "completed"
rows = json.loads((ROOT / "results.json").read_text())
cases = list(dict.fromkeys(row["case"] for row in rows))
lookup = {(row["case"], row["network_policy"]): row for row in rows}
assert len(lookup) == len(rows) == len(cases) * len(POLICIES)
comparison = []
for case in cases:
    baseline = lookup[case, "fifo"]
    for policy in POLICIES:
        row = lookup[case, policy]
        result = {"case": case, "network_policy": policy}
        for metric, _ in METRICS:
            value = row[metric]
            assert value > 0
            result[metric.replace("_us", "_ms")] = value / 1000
            result[metric.replace("_us", "_change_vs_fifo_pct")] = 100 * (
                value / baseline[metric] - 1
            )
        comparison.append(result)
with (ROOT / "latency_tradeoffs.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(comparison[0]))
    writer.writeheader()
    writer.writerows(comparison)

lines = [
    "# Latency and makespan comparison",
    "",
    "Existing 36-run sweep: 12 cases, seven requests per case, FIFO compute, shared-switch analytical backend.",
    "Mean/worst latency are arrival-to-final-feedback times. Makespan is maximum rank completion time from simulation time zero.",
    "All times below are simulated milliseconds. Lower is better. These are deterministic synthetic cases, not hardware measurements or statistical trials.",
    "",
    "| Case | Network policy | Mean latency (ms) | Worst latency (ms) | Makespan (ms) | Mean change | Worst change | Makespan change |",
    "|---|---|---:|---:|---:|---:|---:|---:|",
]
for row in comparison:
    lines.append(
        f"| {row['case']} | {row['network_policy']} | {row['mean_flow_ms']:.3f} | "
        f"{row['worst_flow_ms']:.3f} | {row['makespan_ms']:.3f} | "
        f"{row['mean_flow_change_vs_fifo_pct']:+.2f}% | "
        f"{row['worst_flow_change_vs_fifo_pct']:+.2f}% | "
        f"{row['makespan_change_vs_fifo_pct']:+.2f}% |"
    )
lines += [
    "",
    "## Case counts versus FIFO",
    "",
    "Negative changes are improvements; zero denotes a tie (within 1e-6 percentage points).",
    "",
]
for policy in POLICIES[1:]:
    lines.append(f"### {policy}")
    for metric, title in METRICS:
        changes = [
            row[metric.replace("_us", "_change_vs_fifo_pct")]
            for row in comparison
            if row["network_policy"] == policy
        ]
        better = sum(value < -1e-6 for value in changes)
        worse = sum(value > 1e-6 for value in changes)
        lines.append(
            f"- {title}: {better} improved, {len(changes) - better - worse} tied, {worse} worsened; change range {min(changes):+.2f}% to {max(changes):+.2f}%."
        )
    lines.append("")
(ROOT / "latency_tradeoffs.md").write_text("\n".join(lines) + "\n")

fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)
for ax, (metric, title) in zip(axes, METRICS):
    for index, policy in enumerate(POLICIES):
        ax.bar(
            [x + (index - 1) * 0.25 for x in range(len(cases))],
            [lookup[case, policy][metric] / 1000 for case in cases],
            width=0.25,
            label=policy,
        )
    ax.set_title(title)
    ax.set_ylabel("Simulated ms")
    ax.grid(axis="y", alpha=0.25)
axes[0].legend()
axes[-1].set_xticks(
    range(len(cases)),
    [case.replace("-interval-", "\narrival interval: ") + " us" for case in cases],
    rotation=40,
    ha="right",
)
fig.suptitle(
    "Scheduler tradeoffs: FIFO compute, varied network policy — seven requests per case"
)
fig.tight_layout()
fig.savefig(ROOT / "latency_tradeoffs.png", dpi=150)
plt.close(fig)
print("\n".join(lines))
print("Saved latency_tradeoffs.csv, latency_tradeoffs.md, latency_tradeoffs.png")
