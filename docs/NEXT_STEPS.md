# Future work

The four-axis sensitivity study (network bandwidth, latency, topology, and HBM
bandwidth on a fixed Llama-3.3-70B-dimensioned disaggregated workload) is complete;
see [RESULTS.md](RESULTS.md) and [INFERENCE_STUDY.md](INFERENCE_STUDY.md). This page
lists what a follow-on project could add. None of it is required for the current
study to stand.

## Fidelity

- **Profiled compute durations.** Replace the roofline estimates with timings
  captured from real Llama kernels on hardware, moving from
  specification-derived to measurement-validated.
- **Calibrated vendor models.** The vendor scenarios vary only bandwidth on a
  generic FullyConnected fabric. Real models would add each platform's actual
  topology, per-link rates, switch behavior, and latency.
- **Packet-level congestion.** The analytical backend models the Switch as a
  routing hop, not a congesting buffer. A packet-level backend (ns-3) would make
  topology and contention results reflect real queueing.

## Scope

- **Concurrent requests.** The current workload is one batch with a bulk handoff.
  Multiple overlapping requests would allow tail-latency and interference analysis.
- **Phase-aware network scheduling.** Prioritizing decode traffic over bulk KV
  traffic was explored and shelved because the analytical backend does not model
  link queuing and the packet-level effect was small and load-dependent; see the
  future-work note in [RESULTS.md](RESULTS.md). The C++ patches remain in the image
  build (inert for this study).

## Verification a follow-on should keep

- Hand-check one transfer's serialization and latency against recorded units.
- Confirm within-group collectives and the cross-group KV handoff conserve bytes.
- Change exactly one variable per comparison and keep the workload trace fixed.
- Compare against a primary published measurement before calling any model
  calibrated; otherwise label it specification-derived or synthetic.
