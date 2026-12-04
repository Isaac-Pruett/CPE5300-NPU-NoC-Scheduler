"""Generate the experiment-suite figures and a summary table.

Four controlled sweeps on the same fixed Llama-3.3-70B-dimensioned workload, each
isolating one variable:

  1. network bandwidth   (fixed topology, latency, compute)
  2. network latency     (fixed bandwidth, topology, compute)
  3. network topology    (fixed bandwidth, latency, compute)
  4. HBM bandwidth        (fixed network and FLOPs; roofline compute)

Plus vendor scale-up bandwidth scenarios overlaid on the bandwidth curve.

Run inside the container:
    docker compose run --rm scheduler python -m experiments.plot_option_d
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path("results/raw")
OUT = Path("results")


def _ends(run_dir: Path) -> tuple[dict[int, int], dict[int, str], dict[int, str]]:
    events = json.loads((run_dir / "events.json").read_text())["events"]
    name = {e["event_id"]: e["name"] for e in events}
    phase = {e["event_id"]: e.get("phase") for e in events}
    ends: dict[int, int] = {}
    with (run_dir / "event_timing.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row.get("end_cycle"):
                ends[int(row["event_id"])] = int(row["end_cycle"])
    return ends, name, phase


def _kv_and_total(run_dir: Path) -> tuple[int, int]:
    ends, name, _ = _ends(run_dir)
    kv = max((c for i, c in ends.items() if "kv_xfer" in name.get(i, "")), default=0)
    return kv, max(ends.values())


# ----- data extraction -------------------------------------------------------

def network_sweep(bandwidths: list[int]) -> list[dict]:
    rows = []
    for bw in bandwidths:
        kv, total = _kv_and_total(RESULTS / f"netsweep_bw{bw}")
        rows.append({"bandwidth_gbps": bw, "kv_handoff_end": kv, "total": total})
    return rows


def latency_sweep(latencies: list[int]) -> list[dict]:
    rows = []
    for lat in latencies:
        _, total = _kv_and_total(RESULTS / f"latsweep_{lat}")
        rows.append({"latency_ns": lat, "total": total})
    return rows


def topology_sweep() -> list[dict]:
    rows = [{"topology": "FullyConnected", "total": _kv_and_total(RESULTS / "netsweep_bw50")[1]}]
    for topo in ("Switch", "Ring"):
        run = RESULTS / f"smoke_topo_{topo}"
        if run.exists():
            rows.append({"topology": topo, "total": _kv_and_total(run)[1]})
    return rows


def compute_sweep(points: list[str]) -> list[dict]:
    rows = []
    for pt in points:
        summary = json.loads((RESULTS / f"compsweep_{pt}" / "summary.json").read_text())
        roofline = summary["parameters"]["roofline"]
        rows.append(
            {
                "hbm_tbps": roofline["hbm_bytes_per_s"] / 1e12,
                "prefill_us": summary["parameters"]["prefill_layer_compute_us"],
                "decode_us": summary["parameters"]["decode_layer_compute_us"],
            }
        )
    return rows


VENDORS = [
    ("rubin_scaleup", "Rubin", 1800),
    ("mi455x_scaleup", "MI455X", 1800),
    ("ironwood_scaleup", "Ironwood", 600),
    ("jalapeno_synth", "Jalapeno*", 300),
]


def vendor_points() -> list[dict]:
    rows = []
    for key, label, bw in VENDORS:
        run = RESULTS / f"vendor_{key}"
        if run.exists():
            rows.append({"label": label, "bandwidth_gbps": bw, "total": _kv_and_total(run)[1]})
    return rows


# ----- figures ---------------------------------------------------------------

def _annotate_vendors_without_overlap(ax, vendors: list[dict]) -> None:
    """Place vendor markers, merging labels that share a bandwidth so none overlap.

    Vendors at the same bandwidth (e.g. Rubin and MI455X at 1800) are plotted once
    and their names joined, so no two labels print on top of each other.
    """
    by_bw: dict[int, dict] = {}
    for v in vendors:
        slot = by_bw.setdefault(v["bandwidth_gbps"], {"total": v["total"], "labels": []})
        slot["labels"].append(v["label"])
    for i, (bw, slot) in enumerate(sorted(by_bw.items())):
        y = slot["total"] / 1e9
        ax.scatter([bw], [y], marker="*", s=200, color="crimson", zorder=6)
        # Alternate label above/below the point to avoid crowding on the flat tail.
        dy = 12 if i % 2 == 0 else -18
        ax.annotate(
            " / ".join(slot["labels"]),
            (bw, y),
            textcoords="offset points",
            xytext=(0, dy),
            fontsize=8,
            ha="center",
            color="crimson",
        )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    net = network_sweep([10, 25, 50, 100, 200, 400, 800, 1800])
    lat = latency_sweep([100, 500, 2000, 10000, 50000])
    topo = topology_sweep()
    comp = compute_sweep(["lowmem", "mem1", "mem3", "mem8", "mem20"])
    vendors = vendor_points()

    # 1. Network bandwidth, with vendor overlay.
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bws = [r["bandwidth_gbps"] for r in net]
    ax.plot(bws, [r["total"] / 1e9 for r in net], "o-", label="Total completion")
    ax.plot(bws, [r["kv_handoff_end"] / 1e9 for r in net], "s--", label="KV handoff end")
    _annotate_vendors_without_overlap(ax, vendors)
    ax.set_xscale("log")
    ax.set_xlabel("Network bandwidth (GB/s per direction, log scale)")
    ax.set_ylabel("Time (billion cycles)")
    ax.set_title("Network bandwidth sensitivity\n(fixed workload, topology, latency, compute)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_network_bandwidth.png", dpi=130)

    # 2. Network latency.
    fig2, ax2 = plt.subplots(figsize=(6.5, 4.2))
    ax2.plot([r["latency_ns"] for r in lat], [r["total"] / 1e9 for r in lat], "o-", color="tab:green")
    ax2.set_xscale("log")
    ax2.set_xlabel("Link latency (ns, log scale)")
    ax2.set_ylabel("Total completion (billion cycles)")
    ax2.set_title("Network latency sensitivity\n(fixed 50 GB/s FullyConnected, workload, compute)")
    ax2.grid(True, which="both", alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(OUT / "fig2_network_latency.png", dpi=130)

    # 3. Topology (bar chart).
    fig3, ax3 = plt.subplots(figsize=(6.5, 4.2))
    labels = [r["topology"] for r in topo]
    totals = [r["total"] / 1e9 for r in topo]
    bars = ax3.bar(labels, totals, color=["tab:blue", "tab:orange", "tab:red"][: len(labels)])
    for b, t in zip(bars, totals):
        ax3.annotate(f"{t:.2f}B", (b.get_x() + b.get_width() / 2, t), ha="center",
                     va="bottom", fontsize=9, xytext=(0, 2), textcoords="offset points")
    ax3.set_ylabel("Total completion (billion cycles)")
    ax3.set_title("Network topology sensitivity\n(fixed 50 GB/s, 500 ns, workload, compute)")
    ax3.grid(True, axis="y", alpha=0.3)
    fig3.tight_layout()
    fig3.savefig(OUT / "fig3_network_topology.png", dpi=130)

    # 4. Compute / HBM roofline.
    fig4, ax4 = plt.subplots(figsize=(6.5, 4.2))
    hbm = [r["hbm_tbps"] for r in comp]
    ax4.plot(hbm, [r["prefill_us"] for r in comp], "o-", label="Prefill layer (compute-bound)")
    ax4.plot(hbm, [r["decode_us"] for r in comp], "s-", label="Decode layer (memory-bound)")
    ax4.set_xscale("log")
    ax4.set_yscale("log")
    ax4.set_xlabel("HBM bandwidth (TB/s, log scale)")
    ax4.set_ylabel("Per-layer time (us, log scale)")
    ax4.set_title("Compute/memory roofline: prefill vs decode\n(fixed FLOPs, workload, network)")
    ax4.grid(True, which="both", alpha=0.3)
    ax4.legend()
    fig4.tight_layout()
    fig4.savefig(OUT / "fig4_compute_roofline.png", dpi=130)

    (OUT / "experiment_suite_data.json").write_text(
        json.dumps(
            {
                "network_bandwidth": net,
                "network_latency": lat,
                "network_topology": topo,
                "compute_roofline": comp,
                "vendors": vendors,
            },
            indent=2,
        )
        + "\n"
    )
    for figure in (
        "fig1_network_bandwidth",
        "fig2_network_latency",
        "fig3_network_topology",
        "fig4_compute_roofline",
    ):
        print(f"wrote results/{figure}.png")
    print("wrote results/experiment_suite_data.json")


if __name__ == "__main__":
    main()
