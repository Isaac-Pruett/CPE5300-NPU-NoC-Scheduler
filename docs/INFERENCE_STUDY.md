# Inference study: compute vs communication in disaggregated Llama inference

This study measures how a fixed eight-chip disaggregated prefill/decode Llama
workload responds to two independent variables, one at a time:

1. **Network bandwidth** on the interconnect (communication axis).
2. **HBM bandwidth** of the accelerator (compute/memory axis, via the roofline
   model).

Everything else is held constant: the workload (80 layers, batch 4, 1024 prompt
tokens, 16 output tokens), rank placement (TP4 prefill 0-3, TP4 decode 4-7),
topology, and precision. Only one variable changes per sweep, so each result is
attributable to that variable.

Simulator: ASTRA-sim, congestion-aware analytical backend. Compute durations come
from the roofline model in [COMPUTE_MODEL.md](COMPUTE_MODEL.md). No model weights
are loaded; transfers are modeled as sizes.

## Hypotheses

- **H1 (network):** Increasing network bandwidth reduces KV-handoff time and total
  completion, but with diminishing returns, because fixed compute eventually
  dominates. The KV handoff is on the critical path between prefill and decode.
- **H2 (compute):** Prefill is compute-bound and insensitive to HBM bandwidth;
  decode is memory-bound and its per-layer time scales inversely with HBM
  bandwidth. The two phases therefore respond to different hardware resources.

## Experiment 1: network bandwidth sweep

Fixed FullyConnected eight-rank fabric, 500 ns link latency, one chip profile
(1 PFLOP/s BF16, 3.35 TB/s HBM). Only per-direction bandwidth changes.

| Bandwidth (GB/s) | KV handoff end (cycles) | Total completion (cycles) |
| ---: | ---: | ---: |
| 10 | 2,829,170,500 | 3,683,953,045 |
| 25 | 1,910,420,500 | 2,752,027,000 |
| 50 | 1,604,170,500 | 2,441,385,000 |
| 100 | 1,451,045,500 | 2,286,056,800 |
| 200 | 1,374,483,000 | 2,208,399,900 |
| 400 | 1,336,201,270 | 2,169,570,970 |

![Network sweep](../scheduler/results/option_d_network_sweep.png)

**Result:** Total completion falls from 3.68B cycles at 10 GB/s to 2.17B at
400 GB/s, a 1.70x reduction. Most of the gain is realized by 50 GB/s; going from
200 to 400 GB/s changes total completion by under 2%. The KV handoff tracks below
total completion and shows the same knee, confirming it is on the critical path
but is not the sole cost. H1 is supported: bandwidth helps with clear diminishing
returns as the fixed compute floor dominates.

## Experiment 2: compute/memory (roofline) sweep

Fixed network (generic 50 GB/s FullyConnected). Fixed peak FLOPs (1 PFLOP/s BF16).
Only HBM bandwidth changes, moving the roofline balance.

| HBM (TB/s) | Prefill layer (us) | Decode layer (us) | Prefill bound | Decode bound |
| ---: | ---: | ---: | --- | --- |
| 0.50 | 16,218 | 4,609 | compute | memory |
| 1.00 | 16,218 | 2,304 | compute | memory |
| 3.35 | 16,218 | 688 | compute | memory |
| 8.00 | 16,218 | 288 | compute | memory |
| 20.00 | 16,218 | 115 | compute | memory |

![Compute sweep](../scheduler/results/option_d_compute_sweep.png)

**Result:** Prefill per-layer time is flat at 16,218 us across the entire HBM
range because it is compute-bound; more memory bandwidth does not help it. Decode
per-layer time falls from 4,609 us to 115 us (40x) as HBM bandwidth rises, because
decode is memory-bound: it re-reads the KV cache and weights while performing little
compute (decode compute time is 15.8 us throughout, never the bottleneck). H2 is
supported.

## Experiment 3: vendor scale-up bandwidths on the sensitivity curve

The same fixed workload is run at the published scale-up (per-direction)
bandwidths of four current accelerators, placed on the experiment-1 curve. These
are **specification-derived bandwidth scenarios on the generic FullyConnected
fabric**, not calibrated vendor models: only the bandwidth number comes from the
vendor; topology, latency, and compute are held at the study defaults.

| Scenario | Per-direction bandwidth (GB/s) | Total completion (cycles) | Source basis |
| --- | ---: | ---: | --- |
| NVIDIA Rubin (NVLink 6) | 1800 | 2,139,364,611 | 3.6 TB/s bidirectional per GPU |
| AMD MI455X (UALink) | 1800 | 2,139,364,611 | ~1.8 TB/s unidirectional per GPU |
| Google Ironwood (ICI) | 600 | 2,156,623,193 | ~6x200 GB/s per chip |
| Jalapeno (synthetic) | 300 | 2,182,504,346 | no public per-link spec; placeholder |

Bandwidth conversions to GB/s per direction: a figure quoted as bidirectional is
halved; a figure quoted as unidirectional is used as is. Rubin's 3.6 TB/s
bidirectional and MI455X's 1.8 TB/s unidirectional both map to 1800 GB/s per
direction, so they coincide here.

![Network sweep with vendors](../scheduler/results/option_d_network_sweep.png)

**Result:** All four scenarios land on the flat tail of the sensitivity curve. The
spread between the highest-bandwidth (Rubin/MI455X, 1800) and the synthetic
low point (Jalapeno, 300) is only about 2% of total completion
(2.139B vs 2.183B cycles). For this workload, the differences between modern
scale-up interconnects are negligible because all of them operate well past the
bandwidth knee identified in experiment 1; completion is set by compute, not by
which fast interconnect is used.

The Jalapeno row is a synthetic placeholder: no reliable public per-link
interconnect specification was found, so its bandwidth is not a vendor figure and
must not be cited as one.

## Interpretation: where the time goes

The two experiments isolate the two cost centers of disaggregated inference:

- **Prefill** is compute-bound. It is helped by FLOPs, not by HBM or network
  bandwidth. In experiment 1 it set a floor that network bandwidth could not push
  below.
- **Decode** is memory-bound. It is helped by HBM bandwidth. Its network traffic
  per step is small.
- **The KV handoff** is communication-bound and sits on the critical path between
  the phases. It is the part most improved by network bandwidth (experiment 1).

Practically: a disaggregated deployment serving this workload gains from network
bandwidth only up to the point where prefill compute dominates, and gains from HBM
bandwidth specifically for the decode phase. Over-provisioning either resource past
its knee yields little. This is the compute-versus-communication balance the study
set out to characterize.

## Limitations

- Analytical simulator, not measured hardware.
- Compute durations are roofline estimates, not profiled kernels.
- A single batch with a bulk handoff; no concurrent requests or tail-latency
  distribution.
- Bandwidth and HBM points are synthetic sensitivity values, not calibrated to a
  specific commercial accelerator.

## AI assistance disclosure

The simulator infrastructure, roofline model, sweep configuration, and figures were
produced with AI assistance. The hypotheses, experiment design choices, and the
interpretation above are the student's own and should be reviewed and adjusted
before submission.

## Reproduce

```bash
docker compose build
# Network sweep
for bw in 10 25 50 100 200 400; do \
  docker compose run --rm scheduler python -m astra.run \
    --workload disaggregated-prefill-decode --config-dir net_bw_$bw --policy none \
    --chip-profile astra/configs/net_bw_$bw/chip_profile.json \
    --output-dir results/raw/netsweep_bw$bw; done
# Compute sweep
for pt in lowmem mem1 mem3 mem8 mem20; do \
  docker compose run --rm scheduler python -m astra.run \
    --workload disaggregated-prefill-decode --config-dir generic_8rank --policy none \
    --chip-profile astra/configs/_chip_profiles/$pt.json \
    --output-dir results/raw/compsweep_$pt; done
# Vendor scale-up bandwidth scenarios
for v in rubin_scaleup mi455x_scaleup ironwood_scaleup jalapeno_synth; do \
  docker compose run --rm scheduler python -m astra.run \
    --workload disaggregated-prefill-decode --config-dir $v --policy none \
    --chip-profile astra/configs/$v/chip_profile.json \
    --output-dir results/raw/vendor_$v; done
# Figures
docker compose run --rm scheduler python -m experiments.plot_option_d
```
