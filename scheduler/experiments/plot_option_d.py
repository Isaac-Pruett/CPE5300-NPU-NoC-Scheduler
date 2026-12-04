"""Generate the two Option-D figures: network sweep and compute (roofline) sweep.

Reads the saved run directories under results/raw/ and writes two PNGs plus a
small JSON of the extracted numbers. Run inside the container:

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


def network_sweep(bandwidths: list[int]) -> list[dict]:
    rows = []
    for bw in bandwidths:
        ends, name, phase = _ends(RESULTS / f"netsweep_bw{bw}")
        kv = max((c for i, c in ends.items() if "kv_xfer" in name.get(i, "")), default=0)
        total = max(ends.values())
        rows.append({"bandwidth_gbps": bw, "kv_handoff_end": kv, "total": total})
    return rows


def compute_sweep(points: list[str]) -> list[dict]:
    rows = []
    for pt in points:
        summary = json.loads((RESULTS / f"compsweep_{pt}").joinpath("summary.json").read_text())
        roofline = summary["parameters"]["roofline"]
        rows.append(
            {
                "hbm_tbps": roofline["hbm_bytes_per_s"] / 1e12,
                "prefill_us": summary["parameters"]["prefill_layer_compute_us"],
                "decode_us": summary["parameters"]["decode_layer_compute_us"],
                "decode_bound": roofline["decode_bound"],
            }
        )
    return rows


VENDORS = [
    ("rubin_scaleup", "Rubin (NVLink6)", 1800),
    ("mi455x_scaleup", "MI455X (UALink)", 1800),
    ("ironwood_scaleup", "Ironwood (ICI)", 600),
    ("jalapeno_synth", "Jalapeno (synthetic)", 300),
]


def vendor_points() -> list[dict]:
    rows = []
    for key, label, bw in VENDORS:
        run = RESULTS / f"vendor_{key}"
        if not run.exists():
            continue
        ends, _, _ = _ends(run)
        rows.append({"label": label, "bandwidth_gbps": bw, "total": max(ends.values())})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    net = network_sweep([10, 25, 50, 100, 200, 400, 800, 1800])
    fig, ax = plt.subplots(figsize=(6, 4))
    bws = [r["bandwidth_gbps"] for r in net]
    totals = [r["total"] / 1e9 for r in net]
    kvs = [r["kv_handoff_end"] / 1e9 for r in net]
    ax.plot(bws, totals, "o-", label="Total completion")
    ax.plot(bws, kvs, "s--", label="KV handoff end")
    ax.set_xscale("log")
    ax.set_xlabel("Network bandwidth (GB/s per direction, log scale)")
    ax.set_ylabel("Time (billion cycles)")
    ax.set_title("Network sensitivity of disaggregated Llama inference\n(fixed workload and compute)")
    ax.grid(True, which="both", alpha=0.3)
    # Overlay vendor scale-up bandwidth scenarios on the sensitivity curve.
    vendors = vendor_points()
    for v in vendors:
        ax.scatter([v["bandwidth_gbps"]], [v["total"] / 1e9], marker="*", s=180, zorder=5)
        ax.annotate(
            v["label"],
            (v["bandwidth_gbps"], v["total"] / 1e9),
            textcoords="offset points",
            xytext=(0, 8),
            fontsize=7,
            ha="center",
        )
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "option_d_network_sweep.png", dpi=130)

    comp = compute_sweep(["lowmem", "mem1", "mem3", "mem8", "mem20"])
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    hbm = [r["hbm_tbps"] for r in comp]
    pref = [r["prefill_us"] for r in comp]
    dec = [r["decode_us"] for r in comp]
    ax2.plot(hbm, pref, "o-", label="Prefill layer (compute-bound)")
    ax2.plot(hbm, dec, "s-", label="Decode layer (memory-bound)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("HBM bandwidth (TB/s, log scale)")
    ax2.set_ylabel("Per-layer time (us, log scale)")
    ax2.set_title("Roofline: prefill vs decode under varying HBM bandwidth\n(fixed FLOPs, workload, network)")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(OUT / "option_d_compute_sweep.png", dpi=130)

    (OUT / "option_d_data.json").write_text(
        json.dumps(
            {"network_sweep": net, "compute_sweep": comp, "vendors": vendors}, indent=2
        )
        + "\n"
    )
    print("wrote results/option_d_network_sweep.png")
    print("wrote results/option_d_compute_sweep.png")
    print("wrote results/option_d_data.json")


if __name__ == "__main__":
    main()
