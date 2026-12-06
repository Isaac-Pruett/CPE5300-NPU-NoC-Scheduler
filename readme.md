# Compute vs communication in disaggregated LLM inference

**Research question:** For a fixed eight-chip disaggregated prefill/decode Llama
workload, how does performance split between compute and communication, and which
dominates under different network and memory conditions?

**Answer (measured):** Prefill is compute-bound, decode is memory-bound, and the
KV-cache handoff is communication-bound on the critical path. Network bandwidth
helps with sharp diminishing returns past a knee; HBM bandwidth helps decode
specifically (40x) while leaving prefill unchanged. See
[docs/RESULTS.md](docs/RESULTS.md) and [docs/INFERENCE_STUDY.md](docs/INFERENCE_STUDY.md).

## Overview

- Eight simulated accelerators: TP4 prefill worker (ranks 0-3), TP4 decode worker
  (ranks 4-7), connected through a shared switch.
- Workload dimensions are based on Llama-3.3-70B; per-layer compute is
  roofline-estimated. No model weights are loaded.
- Two independent sweeps (network bandwidth; HBM bandwidth) isolate the
  communication and compute/memory cost centers.
- Phase-aware network scheduling was explored and is noted as future work.

## Quick start

With Docker running, from the repository root:

```bash
docker compose build
make test          # unit + integration tests
# network + compute sweeps and figures: see docs/INFERENCE_STUDY.md "Reproduce"
docker compose run --rm scheduler python -m experiments.plot_option_d
```

Results, config snapshots, event timing, and summaries are written under
`scheduler/results/raw/`.

## Start here

- [Documentation overview](docs/readme.md)
- [What you build vs. what is done](docs/YOUR_PART.md)
- [Results and reproduction](docs/RESULTS.md)
- [Compute model (roofline)](docs/COMPUTE_MODEL.md)
- [Prior work and justification](docs/PRIOR_WORK.md)
- [Workload specification](docs/WORKLOAD_SPEC.md)
- [Architecture and model boundaries](docs/ARCHITECTURE.md)
- [Command reference](scheduler/README.md)

## Scope and honesty

Results are from a simulator, not hardware. Compute times are roofline estimates,
not profiled kernels. The contention workload is a controlled scenario built to
create shared-link contention, not a production serving trace. These boundaries
are stated in [docs/RESULTS.md](docs/RESULTS.md).
