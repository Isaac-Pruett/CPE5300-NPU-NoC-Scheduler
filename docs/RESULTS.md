# Results: scheduler tradeoffs and exploratory Llama sensitivity

## Current status (December 6, 2026)

The verified scheduler result is an **average-latency versus worst-request and
makespan tradeoff**. With FIFO compute fixed, phase-aware analytical network
scheduling improved mean request latency in 11 of 12 synthetic cases, but worsened
worst-request latency in 7 and makespan in 8. SJF produced mixed latency results.
See [SCHEDULER_RESULTS.md](SCHEDULER_RESULTS.md) for methods, the full comparison,
archived evidence, reproduction commands, and validation (197 full-suite tests;
a separate 43-test targeted rerun).

The Llama results below are **historical/exploratory, not final quantitative
conclusions**. Review found full-layer roofline work charged to each TP4 rank,
GQA-inconsistent projection FLOPs, and an unresolved GB/s versus GiB/s convention.
The plotter's KV completion timestamp also includes preceding prefill work; it
must not be interpreted as isolated KV transfer duration. Numerical verification
claims below do not resolve these issues. Correct the accounting and regenerate
curves before relying on absolute times, bandwidth knees, or vendor comparisons.

## Archived Llama sensitivity results

The original study described the following result. A fixed eight-chip disaggregated prefill/decode
Llama-3.3-70B-dimensioned workload is measured under four independent sweeps, each
isolating one variable: network bandwidth, network latency, network topology, and
the accelerator's HBM bandwidth (compute/memory balance).

Full analysis, hypotheses, figures, and interpretation are in
[INFERENCE_STUDY.md](INFERENCE_STUDY.md). This page is the summary. All numbers are
analytical-simulator trends, not hardware measurements.

## System

- Eight simulated accelerators: TP4 prefill worker (ranks 0-3), TP4 decode worker
  (ranks 4-7), with a bulk KV-cache handoff between them.
- Workload dimensions based on Llama-3.3-70B (80 layers, batch 4, 1024 prompt
  tokens, 16 output tokens, BF16). No weights are loaded.
- Per-layer compute from a first-order roofline model ([COMPUTE_MODEL.md](COMPUTE_MODEL.md)).
- Backend: ASTRA-sim congestion-aware analytical. Only one variable changes per
  sweep.

## Result 1: network bandwidth (communication axis)

Fixed workload and compute; only interconnect bandwidth varies.

| Bandwidth (GB/s) | Total completion (cycles) |
| ---------------: | ------------------------: |
|               10 |             3,683,953,045 |
|               50 |             2,441,385,000 |
|              400 |             2,169,570,970 |
|             1800 |             2,139,364,611 |

Total completion improves about 1.7x from 10 to 1800 GB/s, with most of the gain
by 50 GB/s and under 2% beyond 200 GB/s. The KV handoff sits on the critical path.
Bandwidth helps with clear diminishing returns once fixed compute dominates.

## Result 2: network latency

Fixed 50 GB/s FullyConnected; only link latency varies. Total completion is nearly
flat from 100 to 2,000 ns, rises ~6% by 10,000 ns, and climbs ~31% only at
50,000 ns. The workload is largely latency-insensitive until latency is very large.

## Result 3: network topology

Fixed 50 GB/s, 500 ns; only topology varies. FullyConnected (2.44B cycles) is
fastest; a shared Switch is ~13% slower (2.76B); a Ring is ~26% slower (3.08B),
because its TP collectives and KV handoff take more hops. (Analytical Switch is a
routing hop, not a congesting buffer, so this is a path-length comparison.)

## Result 4: HBM bandwidth (compute/memory axis)

Fixed workload and network; only the accelerator's HBM bandwidth varies.

| HBM (TB/s) |     Prefill layer (us) |    Decode layer (us) |
| ---------: | ---------------------: | -------------------: |
|       0.50 | 16,218 (compute-bound) | 4,609 (memory-bound) |
|       3.35 | 16,218 (compute-bound) |   688 (memory-bound) |
|      20.00 | 16,218 (compute-bound) |   115 (memory-bound) |

Prefill is compute-bound and flat across the HBM range. Decode is memory-bound and
scales ~40x with HBM bandwidth. The two phases respond to different resources.

## Result 5: vendor scale-up bandwidths

The same workload run at published per-direction scale-up bandwidths (Rubin 1800,
MI455X 1800, Ironwood 600, Jalapeno 300-synthetic) all land on the flat tail of the
network curve. The spread between the fastest and slowest is about 2% of total
completion. For this workload, the choice between modern scale-up interconnects
barely matters because all are past the bandwidth knee; compute sets the time.
These are specification-derived bandwidth scenarios, not calibrated vendor models;
the Jalapeno point is a synthetic placeholder (no public per-link spec).

## Verification

Each axis was checked against first-principles theory and matches to better than
0.3%: topology ordering follows hop count; decode time scales as 1/HBM
(`decode x HBM` constant to 0.2%); KV transfer time scales as 1/bandwidth
(`transfer x BW` constant to 0.3%); prefill is flat in HBM; a hand calculation
reproduces the per-shard transfer time. See the verification table in
[INFERENCE_STUDY.md](INFERENCE_STUDY.md).

## The finding

Across four axes: prefill is compute-bound, decode is memory-bound, and the KV
handoff is communication-bound on the critical path. A disaggregated deployment for
this workload gains from network bandwidth only up to the compute floor, from HBM
bandwidth specifically for decode, and from a fuller topology; it is largely
indifferent to link latency and to the choice among fast modern interconnects
(which is why four vendor scenarios produce near-identical completion). This is the
compute-versus-communication balance the project set out to characterize. All
results are analytical-simulator trends, not hardware predictions.

## Reproduce

```bash
docker compose build
make test
# then the sweeps and figures (see INFERENCE_STUDY.md "Reproduce")
docker compose run --rm scheduler python -m experiments.plot_option_d
```

Figures: `scheduler/results/fig1_network_bandwidth.png`,
`fig2_network_latency.png`, `fig3_network_topology.png`,
`fig4_compute_roofline.png`, with data in `experiment_suite_data.json`.

## Current scheduler scope

Runtime Python compute and analytical link-queue scheduling are active and can be
selected independently with `--policy` and `--network-policy`. The measured
scheduler findings use a separate many-request workload, not the single-batch
Llama generator. They do not require or exercise ns-3. The Docker image also
compiles the patched packet-level backend, but the Python runner exposes only the
two analytical backends. Analytical arbitration is not detailed packet-buffer
modeling, and packet-level or hardware validation remains future work.

See [SCHEDULER_RESULTS.md](SCHEDULER_RESULTS.md) rather than inferring current policy
support from the historical Llama study.

## Supporting documents

- [Inference study](INFERENCE_STUDY.md): full hypotheses, tables, figures, interpretation.
- [Compute model](COMPUTE_MODEL.md): roofline per-layer timing.
- [Workload specification](WORKLOAD_SPEC.md): Llama-based workload dimensions.
- [Prior work](PRIOR_WORK.md): literature context.
