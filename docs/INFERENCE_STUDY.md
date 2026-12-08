# Inference study: what governs disaggregated Llama inference time

> **Review status — exploratory historical analysis.** The student analysis below
> is preserved, not revalidated. Archived curves charge full-layer compute to each
> TP4 rank and use MHA-like projection FLOPs despite GQA parameter-byte accounting;
> TP/GQA modeling is not yet corrected. SI/binary bandwidth discrepancies and
> absolute KV completion timestamps vs handoff durations remain unresolved, so
> quantitative knees, speedups, and validation claims below are provisional.
> Sweep helpers also retain prompt-forwarding, output-naming, and partial-run
> checking defects. See [correctness priorities](NEXT_STEPS.md) and the separate
> [verified scheduler report](SCHEDULER_RESULTS.md); scheduler validation is not
> validation of these Llama curves or packet-level/hardware behavior.

This study measures how a fixed eight-chip disaggregated prefill/decode workload,
dimensioned like Llama-3.3-70B, responds to four variables, changing exactly one
at a time:

1. **Network bandwidth** (interconnect speed)
2. **Network latency** (per-link delay)
3. **Network topology** (how the chips are connected)
4. **HBM bandwidth** (the accelerator memory system, via a roofline model)
5. **Prompt Length** (how can the user reshape there prompt for better or worse performance)

Everything not under test is held constant: the workload (80 layers, batch 4,
1024 prompt tokens, 16 output tokens), TP4 prefill on ranks 0-3, TP4 decode on
ranks 4-7, the bulk KV handoff, and precision. Because only one variable changes
per sweep, each result is attributable to that variable.

Simulator: ASTRA-sim, congestion-aware analytical backend. Per-layer compute comes
from the roofline model in [COMPUTE_MODEL.md](COMPUTE_MODEL.md). No model weights
are loaded; transfers are modeled as byte sizes. Results are from a simulator, not
measured hardware, and the compute durations are first-order estimates; read the
figures as trends and relative comparisons rather than absolute predictions.

Regenerate every figure and the data table with:

```bash
docker compose run --rm scheduler python -m experiments.plot_option_d
```

## Hypotheses

- **H1 (bandwidth):** More network bandwidth reduces KV-handoff and total time,
  with diminishing returns once fixed compute dominates.
- **H2 (latency):** Link latency matters little until it is large relative to
  transfer time, because the workload is bandwidth- and compute-dominated.
- **H3 (topology):** A fuller topology (more direct paths) completes faster than
  Ring or a single shared Switch, because the TP collectives and KV handoff take
  fewer hops.
- **H4 (compute):** Prefill is compute-bound and insensitive to HBM bandwidth;
  decode is memory-bound and scales inversely with HBM bandwidth.
- **H5 (prompt-length)** Leads to a larger KV-cache model since the input tokens are now greater

## Experiment 1: network bandwidth

Fixed FullyConnected fabric, 500 ns latency, one chip profile. Only per-direction
bandwidth changes.

| Bandwidth (GB/s) | KV handoff end (cycles) | Total completion (cycles) |
| ---------------: | ----------------------: | ------------------------: |
|               10 |           2,829,170,500 |             3,683,953,045 |
|               50 |           1,604,170,500 |             2,441,385,000 |
|              400 |           1,336,201,270 |             2,169,570,970 |
|             1800 |           1,306,426,911 |             2,139,364,611 |

![Network bandwidth](../scheduler/results/fig1_network_bandwidth.png)

**Result:** Total completion falls about 1.7x from 10 to 1800 GB/s, but most of the
gain is realized by roughly 50 GB/s and under ~2% is left beyond 200 GB/s. The KV
handoff tracks below total completion with the same knee, consistent with it being
on the critical path. H1 is supported in this model.

## Experiment 2: network latency

Fixed 50 GB/s FullyConnected. Only per-link latency changes.

| Latency (ns) | Total completion (cycles) |
| -----------: | ------------------------: |
|          100 |             2,435,222,600 |
|          500 |             2,441,385,000 |
|        2,000 |             2,464,494,000 |
|       10,000 |             2,587,742,000 |
|       50,000 |             3,203,982,000 |

![Network latency](../scheduler/results/fig2_network_latency.png)

**Result:** Total completion is nearly flat from 100 to 2,000 ns and rises only
~6% by 10,000 ns, then climbs sharply at 50,000 ns (+31% vs 500 ns). For realistic
link latencies this workload is insensitive to latency; it only bites when latency
becomes very large relative to transfer time. H2 is supported in this model.

## Experiment 3: network topology

Fixed 50 GB/s, 500 ns. Only the topology changes. TP rings remain explicit
point-to-point operations in the workload; the topology sets how those messages
are routed.

| Topology       | Total completion (cycles) | vs FullyConnected |
| -------------- | ------------------------: | ----------------: |
| FullyConnected |             2,441,385,000 |          baseline |
| Switch         |             2,759,730,000 |              +13% |
| Ring           |             3,084,303,000 |              +26% |

![Network topology](../scheduler/results/fig3_network_topology.png)

**Result:** FullyConnected is fastest; a single shared Switch is ~13% slower; a
Ring is ~26% slower. The ordering follows path length and sharing: Ring forces
multi-hop paths for the TP collectives and the cross-group KV handoff, and the
Switch funnels traffic through one device. H3 is supported in this model. Note the
analytical backend represents the Switch as a routing hop rather than a fully
congesting shared buffer, so this is a path-length/structure comparison, not a
packet-level congestion study.

**Relation to real interconnects (one-dimensional approximation).** These three
single-dimension fabrics loosely correspond to real scale-up fabric families:
switched fabrics such as NVIDIA NVLink/NVSwitch and AMD UALink resemble the
`Switch` case, while a mesh/torus fabric such as Google TPU ICI resembles the
`Ring` case. This is an approximation: our pinned analytical congestion-aware
backend supports only one-dimensional topologies (it rejects multi-dimensional
configurations with `only support 1-dim topology`). The ASTRA-sim project does
represent real systems as multi-dimensional hierarchies on its other backends (for
example DGX-2 as a two-dimensional `Switch_Switch` network and a Cloud TPU pod as a
two-dimensional `Ring_Ring` torus); reproducing that hierarchical structure would
require a multi-dimensional backend and is left as future work. We therefore treat
the topology result as a single-dimension structural comparison, not a faithful
model of any vendor's physical fabric.

## Experiment 4: compute/memory (roofline)

Fixed 50 GB/s FullyConnected. Fixed peak FLOPs (1 PFLOP/s BF16). Only HBM bandwidth
changes, moving the roofline balance.

| HBM (TB/s) | Prefill layer (us) | Decode layer (us) | Prefill bound | Decode bound |
| ---------: | -----------------: | ----------------: | ------------- | ------------ |
|       0.50 |             16,218 |             4,609 | compute       | memory       |
|       3.35 |             16,218 |               688 | compute       | memory       |
|      20.00 |             16,218 |               115 | compute       | memory       |

![Compute roofline](../scheduler/results/fig4_compute_roofline.png)

**Result:** Prefill per-layer time is flat at 16,218 us across the whole HBM range
because it is compute-bound; memory bandwidth does not help it. Decode per-layer
time falls ~40x (4,609 to 115 us) as HBM bandwidth rises, because decode is
memory-bound: it re-reads the KV cache and weights while doing little compute.
H4 is supported in this model.

## Experiment 5: vendor scale-up bandwidths on the sensitivity curve

The same fixed workload at the published per-direction scale-up bandwidths of four
current accelerators, placed on the experiment-1 curve. These are
**specification-derived bandwidth scenarios on the generic FullyConnected fabric**,
not calibrated vendor models: only the bandwidth number comes from the vendor;
topology, latency, and compute are held at the study defaults.

| Scenario                | Per-direction BW (GB/s) | Total completion (cycles) | Source basis                         |
| ----------------------- | ----------------------: | ------------------------: | ------------------------------------ |
| NVIDIA Rubin (NVLink 6) |                    1800 |             2,139,364,611 | 3.6 TB/s bidirectional per GPU       |
| AMD MI455X (UALink)     |                    1800 |             2,139,364,611 | ~1.8 TB/s unidirectional per GPU     |
| Google Ironwood (ICI)   |                     600 |             2,156,623,193 | ~6x200 GB/s per chip                 |
| Jalapeno (synthetic)    |                     300 |             2,182,504,346 | no public per-link spec; placeholder |

Conversions to GB/s per direction: a bidirectional figure is halved; a
unidirectional figure is used as is. Rubin and MI455X both map to 1800 GB/s per
direction and so coincide. The Jalapeno row is a synthetic placeholder; its
bandwidth is not a vendor figure and must not be cited as one. Re-verify all vendor
numbers against primary sources before using them in a submitted report.

**Result:** All four land on the flat tail of the bandwidth curve (shown as stars
on fig1). The spread between the highest-bandwidth scenario (Rubin/MI455X, 1800)
and the lowest (Jalapeno, 300) is only ~2% of total completion. For this workload,
the difference between modern scale-up interconnects is negligible because all of
them operate well past the bandwidth knee.

## Verification against first principles

Each axis was checked against what simple theory predicts, not just eyeballed. All
three quantitative checks match to better than 0.3%.

| Check                    | Theory                                                      | Measured                                            | Result           |
| ------------------------ | ----------------------------------------------------------- | --------------------------------------------------- | ---------------- |
| Topology ordering        | FullyConnected (1 hop) < Switch (2 hops) < Ring (multi-hop) | 2.44B < 2.76B < 3.08B cycles                        | matches          |
| Decode vs HBM            | memory-bound, so decode time proportional to 1/HBM          | `decode_us x HBM` = 2304-2305 across 0.5-20 TB/s    | constant to 0.2% |
| KV transfer vs bandwidth | bandwidth-bound, so transfer time proportional to 1/BW      | `transfer_cycles x BW` = 3.12e8 across 10-1800 GB/s | constant to 0.3% |
| Prefill vs HBM           | compute-bound, so flat in HBM                               | 16,218 us at every HBM point                        | exactly flat     |
| Vendor placement         | published bandwidths land on the experiment-1 curve         | all four on the flat tail                           | consistent       |

A hand calculation also matches the transfer model: one 320 MiB KV shard at
50 GB/s takes on the order of 6.7e6 ns by `bytes / bandwidth`, and the simulator
reports ~6.25e6 cycles for that shard (the small gap is the GiB-vs-GB and
shard-rounding convention). This confirms ASTRA is doing real `bytes / bandwidth`
serialization, not an arbitrary delay.

These checks mean the trends in the figures reflect the intended physics
(hop count, roofline balance, link serialization), not simulator artifacts.

## Interpretation: what actually governs the time

The five experiments locate the cost centers of disaggregated inference:

- **Prefill** is compute-bound. Helped by FLOPs, not by HBM or network bandwidth;
  in experiment 1 it sets the floor that bandwidth cannot push below.
- **Decode** is memory-bound. Helped by HBM bandwidth; its network traffic per
  step is small.
- **The KV handoff** is communication-bound and on the critical path; it is the
  part most improved by network bandwidth and most penalized by a Ring topology.
- **Network latency** is a minor factor until it is very large.

Practically: a disaggregated deployment for this workload gains from network
bandwidth only up to the compute floor, from HBM bandwidth specifically for decode,
and from a fuller topology; it is largely indifferent to link latency and to the
choice among fast modern interconnects. This is the compute-versus-communication
balance the project set out to characterize.

## Limitations

- Analytical simulator, not measured hardware; numbers are trends, not predictions.
- Compute durations are first-order roofline estimates, not profiled kernels.
- The Switch topology is modeled as a routing hop, not a congesting shared buffer,
  so topology results are a path-length comparison, not a packet-level congestion
  study.
- A single batch with a bulk handoff; no concurrent requests or tail-latency
  distribution.
- Bandwidth/HBM/latency points are synthetic sensitivity values; vendor bandwidths
  are specification-derived, not calibrated.

## AI assistance disclosure

The simulator infrastructure, roofline model, sweep configuration, and figures were
produced with AI assistance. The hypotheses, experiment choices, and interpretation
should be reviewed and rewritten in the authors' own words before submission, and
the vendor numbers re-verified against primary sources.

## Reproduce

```bash
docker compose build
# Network bandwidth sweep
for bw in 10 25 50 100 200 400 800 1800; do \
  docker compose run --rm scheduler python -m astra.run \
    --workload disaggregated-prefill-decode --config-dir net_bw_$bw --policy none \
    --chip-profile astra/configs/net_bw_$bw/chip_profile.json \
    --output-dir results/raw/netsweep_bw$bw; done
# Latency sweep
for lat in 100 500 2000 10000 50000; do \
  docker compose run --rm scheduler python -m astra.run \
    --workload disaggregated-prefill-decode --config-dir net_lat_$lat --policy none \
    --chip-profile astra/configs/net_lat_$lat/chip_profile.json \
    --output-dir results/raw/latsweep_$lat; done
# Topology (Ring, Switch; FullyConnected = netsweep_bw50)
for topo in Ring Switch; do \
  docker compose run --rm scheduler python -m astra.run \
    --workload disaggregated-prefill-decode --config-dir topo_$topo --policy none \
    --chip-profile astra/configs/topo_$topo/chip_profile.json \
    --output-dir results/raw/smoke_topo_$topo; done
# Compute/HBM roofline sweep
for pt in lowmem mem1 mem3 mem8 mem20; do \
  docker compose run --rm scheduler python -m astra.run \
    --workload disaggregated-prefill-decode --config-dir generic_8rank --policy none \
    --chip-profile astra/configs/_chip_profiles/$pt.json \
    --output-dir results/raw/compsweep_$pt; done
# Vendor scale-up scenarios
for v in rubin_scaleup mi455x_scaleup ironwood_scaleup jalapeno_synth; do \
  docker compose run --rm scheduler python -m astra.run \
    --workload disaggregated-prefill-decode --config-dir $v --policy none \
    --chip-profile astra/configs/$v/chip_profile.json \
    --output-dir results/raw/vendor_$v; done
# Figures + data table
docker compose run --rm scheduler python -m experiments.plot_option_d
```
