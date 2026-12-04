# Results: compute vs communication in disaggregated Llama inference

This is the project's main result. A fixed eight-chip disaggregated prefill/decode
Llama workload is measured under two independent sweeps, isolating the two cost
centers of inference: the interconnect (communication) and the accelerator's memory
system (compute/memory balance).

Full analysis, hypotheses, figures, and interpretation are in
[INFERENCE_STUDY.md](INFERENCE_STUDY.md). This page is the summary.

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
| ---: | ---: |
| 10 | 3,683,953,045 |
| 50 | 2,441,385,000 |
| 400 | 2,169,570,970 |

Total completion improves 1.70x from 10 to 400 GB/s, with most of the gain by
50 GB/s and under 2% beyond 200 GB/s. The KV handoff sits on the critical path.
Bandwidth helps with clear diminishing returns once fixed compute dominates.

## Result 2: HBM bandwidth (compute/memory axis)

Fixed workload and network; only the accelerator's HBM bandwidth varies.

| HBM (TB/s) | Prefill layer (us) | Decode layer (us) |
| ---: | ---: | ---: |
| 0.50 | 16,218 (compute-bound) | 4,609 (memory-bound) |
| 3.35 | 16,218 (compute-bound) | 688 (memory-bound) |
| 20.00 | 16,218 (compute-bound) | 115 (memory-bound) |

Prefill is compute-bound and flat across the HBM range. Decode is memory-bound and
scales 40x with HBM bandwidth. The two phases respond to different resources.

## Result 3: vendor scale-up bandwidths

The same workload run at published per-direction scale-up bandwidths (Rubin 1800,
MI455X 1800, Ironwood 600, Jalapeno 300-synthetic) all land on the flat tail of the
network curve. The spread between the fastest and slowest is about 2% of total
completion. For this workload, the choice between modern scale-up interconnects
barely matters because all are past the bandwidth knee; compute sets the time.
These are specification-derived bandwidth scenarios, not calibrated vendor models;
the Jalapeno point is a synthetic placeholder (no public per-link spec).

## The finding

Prefill is compute-bound, decode is memory-bound, and the KV handoff is
communication-bound on the critical path. A disaggregated deployment gains from
network bandwidth only up to the compute floor, and from HBM bandwidth specifically
for decode. Over-provisioning either past its knee yields little, which is why four
different vendor interconnects produce nearly identical completion for this
workload. This is the compute-versus-communication balance the project set out to
characterize.

## Reproduce

```bash
docker compose build
make test
# then the sweeps and figures (see INFERENCE_STUDY.md "Reproduce")
docker compose run --rm scheduler python -m experiments.plot_option_d
```

Figures: `scheduler/results/option_d_network_sweep.png`,
`scheduler/results/option_d_compute_sweep.png`.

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
