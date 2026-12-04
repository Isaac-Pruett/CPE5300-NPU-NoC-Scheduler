# Project documentation

Reviewed November 29, 2026 against source revision `bbfb0e0` and the current
working tree. This documentation update changes the research framing, not the
simulator implementation.

## Current focus: planned 4P/4D experiment

**How do network bandwidth, latency, and topology affect KV-cache handoff and
decode timing for a fixed eight-chip disaggregated inference workload?**

Ranks 0–3 form one TP4 prefill worker; ranks 4–7 form one TP4 decode worker.
Compute durations, model/batch parameters, collective algorithm, rank mapping and
workload schedule remain identical across runs. Only declared network variables
change. Start with generic parameters, then add verified network-inspired scenarios
for Rubin, MI455X, Ironwood and Jalapeño. These are not yet calibrated chip models.

The existing two-rank pipeline is a regression and learning example, not the
implementation of this plan. A separate `disaggregated-prefill-decode` generator
now supplies dedicated workers, explicit TP rings, and bulk KV handoff. Its tiny
case runs through ASTRA with `generic_8rank` and `--policy none`; see the
[command reference](../scheduler/README.md#eight-rank-disaggregated-prefilldecode).
Full study validation, group/step metric extraction, and frozen network sweeps
remain. Student-written hypotheses/results remain in INFERENCE_STUDY.md.

The accepted workload is an 80-layer Llama-3.3-70B-based synthetic trace with
batch 4, 1024 input tokens, 16 total output tokens, and BF16 KV/activations.
Its prompt KV transfer totals 1.25 GiB, modeled as sizes rather than allocated
payload buffers. Build and validate a tiny development case before scaling up.

## Reading order

| Document                                      | Purpose                                                                        |
| --------------------------------------------- | ------------------------------------------------------------------------------ |
| [Architecture](ARCHITECTURE.md)               | Workloads, data flow, scheduling, telemetry, and model limits                  |
| [Workload specification](WORKLOAD_SPEC.md)    | Accepted study size, tiny case, byte accounting, and laptop constraints        |
| [Next steps](NEXT_STEPS.md)                   | Student implementation milestones and fixed-network-sweep controls             |
| [Hardware modeling](HARDWARE_MODELING.md)     | Target chips, config cleanup, sources, and accuracy gates                      |
| [Command reference](../scheduler/README.md)   | Docker commands, presets, policies, outputs, and auxiliary workflows           |
| [Inference testing notes](INFERENCE_STUDY.md) | Student's own question, hypothesis, results, interpretation, and AI disclosure |

The former support overview, implementation checklist, and standalone flowcharts
have been consolidated into the architecture and next-steps guides. Old root
filenames contain links to their replacements. Detailed CLI instructions remain
in the scheduler README, which is also the package's configured readme.

## Implemented versus planned

| Capability                                         | Current state                                                                                      |
| -------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| Docker build and trace conversion                  | Implemented; both analytical backends are built                                                    |
| Eight-chip TP4 prefill / TP4 decode and KV handoff | Generator and CLI implemented; tiny end-to-end case validated on generic fabric                    |
| Two-stage prefill/decode workload                  | One request; explicit phase labels and autoregressive dependencies                                 |
| Configuration selection                            | Validated presets or custom directories; exact input snapshots and hashes                          |
| Compute scheduling                                 | Automatically discovered Python `--policy` schedulers, plus `none` where supported; non-preemptive |
| Arrival times                                      | Network-DAG planner rejects nonzero arrivals                                                       |
| Event observations                                 | Ready/start/end callback timestamps, CSV, transition export, Gantt charts                          |
| Phase-level inference results                      | Can be derived from current CSV; no automatic request/token metric report                          |
| Concurrent inference requests                      | Not implemented in the prefill/decode generator                                                    |
| Phase-aware network scheduling                     | Future research only; trace phase/priority labels do not arbitrate links                           |
| Hardware calibration and detailed NoC              | Not implemented                                                                                    |

The student reported 115 tests passing on November 29, 2026. No new test run or
new experimental result is claimed by this documentation edit. Older timing
examples in the command reference are regression examples, not results of the
new sensitivity study.

## Reproducibility and environment

The [Dockerfile](../Dockerfile) pins ASTRA-sim to
`4ce9ecfe746a3ee5fe47559a11d91644d641fa7f`, fetches its required submodules, and
regenerates the C++/Python Chakra bindings with the container's compiler. It
applies three checked-in patches before building:

- [Singleton analytical endpoint](../patches/analytical-single-endpoint.patch)
- [Event timing callbacks](../patches/astra-event-timing.patch)
- [Arrival enforcement](../patches/astra-arrivals.patch)

Summaries identify the simulator revision plus
`+analytical-single-endpoint-v1+event-timing-v1+arrivals-v1`.
The old host `astra-sim` submodule and sibling checkout are not build inputs.
Python edits are visible through the bind mount; dependency, patch, and simulator
changes require an image rebuild. Ubuntu packages and transitive dependencies
are not fully locked, so bit-for-bit rebuild reproducibility is not guaranteed.

Only Docker with Compose is required; Make is an optional wrapper. Make passes
host UID/GID and detects `docker compose` or `docker-compose`. For direct Compose
on Linux with non-default IDs, export `LOCAL_UID=$(id -u)` and
`LOCAL_GID=$(id -g)`. Use `BUILD_JOBS=2 docker compose build` if compilation exceeds
available memory. See the command reference for the supported runtime workflows.

## Research ownership

The project already contains substantial AI-assisted infrastructure and
documentation. Preserve that provenance and follow the course's AI policy.
The student's inference notes should contain their own predictions, experiment
choices, calculations, observations, and interpretation. This consolidation does
not write those notes or claim student authorship of existing code.

## Background references

- [ASTRA-sim documentation](https://astra-sim.github.io/astra-sim-docs/index.html)
- [Analytical backend documentation](https://astra-sim.github.io/astra-network-analytical-docs/index.html)
- [Pinned Chakra guide](https://github.com/astra-sim/chakra/blob/0e3cd40c569f0a4cacb6d961bb56be53407abd2f/USER_GUIDE.md)

Hardware preset assumptions and source links live in their `profile.json` files.
