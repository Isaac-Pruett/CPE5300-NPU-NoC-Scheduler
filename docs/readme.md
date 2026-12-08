# Project documentation

Phase-aware network scheduling for disaggregated prefill/decode LLM inference,
simulated with ASTRA-sim.

## What this project does

**Verified scheduler work:** the latest reported checks are 197 passing tests in
the full Docker suite, 43 passing separate scheduler tests, and 16 successful
compute/network matrix runs. The shared ASTRA-sim Python dependency for ns-3 was
repaired, and the timing parser handles negative records robustly.

[Scheduler results](SCHEDULER_RESULTS.md) documents the existing 36 request-latency
simulations and reproducibility: 12 deterministic seven-request cases, FIFO
compute, network `fifo`/`sjf`/`app-layer-criticality`, `switch_8rank`, and the
congestion-aware analytical backend. Application policy vs FIFO improved/tied/
worsened mean latency in **11/1/0** cases, worst latency in **4/1/7**, and makespan
in **3/1/8**. This is an analytical mean-latency tradeoff, not packet-level or
hardware evidence. Python policies are active runtime scheduling, not removed or
inert code.

**Separate Llama study:** archived eight-rank roofline sensitivity curves remain
exploratory. Full-layer compute is charged to each TP4 rank; projection FLOPs are
MHA-like despite GQA parameter bytes; SI/binary bandwidth units and absolute KV
completion vs handoff duration need reconciliation. TP/GQA modeling is not yet
corrected. Prompt forwarding, output names, and partial-run checks in sweep
helpers also remain unresolved. See [RESULTS.md](RESULTS.md), the review warnings
in [INFERENCE_STUDY.md](INFERENCE_STUDY.md) and [COMPUTE_MODEL.md](COMPUTE_MODEL.md),
and [correctness priorities](NEXT_STEPS.md).

## Reading order

| Document                                  | Purpose                                                                  |
| ----------------------------------------- | ------------------------------------------------------------------------ |
| [Your part](YOUR_PART.md)                 | What is built vs. what you program, understand, and write yourself       |
| [Scheduler results](SCHEDULER_RESULTS.md) | Verified analytical policy results, tradeoffs, and reproducibility       |
| [Llama results](RESULTS.md)               | Archived exploratory results and review status                           |
| [Inference study](INFERENCE_STUDY.md)     | Historical hypotheses, tables, figures, and interpretation; under review |
| [Compute model](COMPUTE_MODEL.md)         | Historical roofline analysis; unresolved TP/GQA accounting               |
| [Prior work](PRIOR_WORK.md)               | Literature supporting the policy and the method                          |

| [Workload specification](WORKLOAD_SPEC.md) | Llama-3.3-70B-based workload dimensions and byte accounting |
| [Architecture](ARCHITECTURE.md) | Workloads, data flow, scheduling, telemetry, model boundaries |
| [Next steps](NEXT_STEPS.md) | Correctness priorities, later extensions, and historical plan |
| [Command reference](../scheduler/README.md) | Docker commands, backends, configs, outputs |
| [Inference testing notes](INFERENCE_STUDY.md) | Student-authored predictions, observations, interpretation |

## Backends

| Backend              | Use                                                 |
| -------------------- | --------------------------------------------------- |
| `congestion-aware`   | Analytical; the study's main backend                |
| `congestion-unaware` | Analytical; speculative-decoding regression         |
| ns-3                 | Compiled in Docker, not exposed as a runner backend |

## Simulator provenance

The [Dockerfile](../Dockerfile) pins ASTRA-sim and applies checked-in patches.
The base support patches are `analytical-single-endpoint-v1`, `event-timing-v1`,
and `arrivals-v1`. Current runtime markers are `runtime-network-policy-v1`,
`astra-transfer-phase-v1`, and `runtime-compute-policy-v1`, not the old phase-aware
tag-patch stack. These support active analytical Python policies and transfer
phase metadata. `patches/astra-shared-python-embedding.patch` repairs the shared
target's Python embedding dependency needed by the ns-3 build. Build success does
not establish packet-level policy results; see [SCHEDULER_RESULTS.md](SCHEDULER_RESULTS.md).

## Reproducibility

Only Docker with Compose is required; Make is an optional wrapper. Source and
results are visible on the host through the `scheduler/` bind mount. Python edits
take effect immediately; patch, dependency, or simulator changes require
`docker compose build`.
