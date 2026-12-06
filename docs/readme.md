# Project documentation

Phase-aware network scheduling for disaggregated prefill/decode LLM inference,
simulated with ASTRA-sim.

## What this project does

A fixed eight-rank disaggregated prefill/decode Llama workload (TP4 prefill on
ranks 0-3, TP4 decode on ranks 4-7, with a bulk KV-cache handoff) is measured under
two independent sweeps: network bandwidth and HBM bandwidth. The study isolates the
communication and compute/memory cost centers of inference. Phase-aware network
scheduling was explored and is noted as future work (see [RESULTS.md](RESULTS.md)).

The headline result and reproduction steps are in [RESULTS.md](RESULTS.md); the
full analysis is in [INFERENCE_STUDY.md](INFERENCE_STUDY.md).

## Reading order

| Document | Purpose |
| --- | --- |
| [Your part](YOUR_PART.md) | What is built vs. what you program, understand, and write yourself |
| [Results](RESULTS.md) | Summary of the measured outcome and how to reproduce |
| [Inference study](INFERENCE_STUDY.md) | Full hypotheses, sweep tables, figures, interpretation |
| [Compute model](COMPUTE_MODEL.md) | Roofline estimation of per-layer compute time |
| [Prior work](PRIOR_WORK.md) | Literature supporting the policy and the method |

| [Workload specification](WORKLOAD_SPEC.md) | Llama-3.3-70B-based workload dimensions and byte accounting |
| [Architecture](ARCHITECTURE.md) | Workloads, data flow, scheduling, telemetry, model boundaries |
| [Future work](NEXT_STEPS.md) | Extensions a follow-on could add; not required for this study |
| [Command reference](../scheduler/README.md) | Docker commands, backends, configs, outputs |
| [Inference testing notes](INFERENCE_STUDY.md) | Student-authored predictions, observations, interpretation |

## Backends

| Backend | Use |
| --- | --- |
| `congestion-aware` | Analytical; the study's main backend |
| `congestion-unaware` | Analytical; speculative-decoding regression |

## Simulator provenance

The [Dockerfile](../Dockerfile) pins ASTRA-sim and applies checked-in patches.
The base support patches are `analytical-single-endpoint-v1`, `event-timing-v1`,
and `arrivals-v1`. The build also carries three phase-aware patches
(`phase-aware-arbiter-v1`, `phase-aware-frontend-v1`, `ns3-phase-aware-pg-v1`) from
the explored-and-shelved phase-aware direction; they are inert for the study
workload and retained only so the image reproduces exactly. See the future-work
note in [RESULTS.md](RESULTS.md).

## Reproducibility

Only Docker with Compose is required; Make is an optional wrapper. Source and
results are visible on the host through the `scheduler/` bind mount. Python edits
take effect immediately; patch, dependency, or simulator changes require
`docker compose build`.
