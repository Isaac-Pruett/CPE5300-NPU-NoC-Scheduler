# Results: compute vs communication in disaggregated Llama inference

This is the project's main result. A fixed eight-chip disaggregated prefill/decode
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

## Future work: phase-aware network scheduling

A phase-aware communication policy (prioritize latency-sensitive decode traffic
over bulk KV traffic) was explored during the project. Demonstrating it required
ASTRA-sim's packet-level ns-3 (HPCC RDMA) backend, because the analytical backend
does not model the link-level packet queuing the policy acts on. The mechanism
worked and changed packet-level timing, but its measured benefit for this workload
was small and load-dependent, so it was not pursued as a main result and the Python
driver was removed to keep the codebase focused on the sensitivity study. The
corresponding C++ patches remain in the image build (inert for the study workload)
so the simulator image reproduces exactly; a future project could rebuild the
policy driver on top of them.

## Supporting documents

- [Inference study](INFERENCE_STUDY.md): full hypotheses, tables, figures, interpretation.
- [Compute model](COMPUTE_MODEL.md): roofline per-layer timing.
- [Workload specification](WORKLOAD_SPEC.md): Llama-based workload dimensions.
- [Prior work](PRIOR_WORK.md): literature context.
