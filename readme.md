# Scheduling and disaggregated LLM inference with ASTRA-sim

## Latest verified scheduler work

The Docker build's shared ASTRA-sim target now declares the Python embedding
dependency needed by ns-3 via `patches/astra-shared-python-embedding.patch`.
The timing parser also handles negative timing records robustly. Latest reported
validation: **197 tests passed in the full Docker suite**, **43 separate scheduler
tests passed**, and **16 compute/network matrix runs succeeded**.

The existing request-latency study contains 36 simulations: 12 deterministic
seven-request cases, FIFO compute, and network policies `fifo`, `sjf`, and
`app-layer-criticality` on `switch_8rank` with the congestion-aware analytical
backend. Against FIFO, the application policy's mean latency improved/tied/worsened
in **11/1/0** cases; worst latency in **4/1/7**; makespan in **3/1/8**. This is a
mean-latency tradeoff, not a universal improvement or packet-level/hardware evidence.
See [scheduler results and reproducibility](docs/SCHEDULER_RESULTS.md).

## Llama study: exploratory, under review

The separate eight-rank Llama-dimensioned workload uses TP4 prefill ranks 0–3,
TP4 decode ranks 4–7, a bulk KV handoff, and roofline-estimated compute; no model
weights are loaded. Its archived sensitivity curves are **exploratory**, not
validated quantitative Llama predictions: full-layer compute is charged to each
TP4 rank, projection FLOPs are MHA-like despite GQA parameter-byte accounting,
bandwidth SI/binary units disagree, and absolute KV completion is not handoff
duration. These issues are not yet corrected. Sweep helpers also retain prompt
forwarding, output-naming, and partial-run checking defects.

See [the Llama results review](docs/RESULTS.md),
[historical inference analysis](docs/INFERENCE_STUDY.md), and
[correctness priorities](docs/NEXT_STEPS.md).

## Quick start

With Docker running, from the repository root:

```bash
docker compose build
make test          # unit + integration tests
# Verified scheduler experiments: see docs/SCHEDULER_RESULTS.md
# Historical Llama sweep/plot commands remain exploratory; see docs/NEXT_STEPS.md.
```

Results, config snapshots, event timing, and summaries are written under
`scheduler/results/raw/`.

## Start here

- [Documentation overview](docs/readme.md)
- [What you build vs. what is done](docs/YOUR_PART.md)
- [Verified scheduler results and reproduction](docs/SCHEDULER_RESULTS.md)
- [Llama results and review status](docs/RESULTS.md)
- [Compute model (roofline)](docs/COMPUTE_MODEL.md)
- [Prior work and justification](docs/PRIOR_WORK.md)
- [Workload specification](docs/WORKLOAD_SPEC.md)
- [Architecture and model boundaries](docs/ARCHITECTURE.md)
- [Command reference](scheduler/README.md)

## Scope and honesty

Results are from an analytical simulator, not packet-level or hardware measurements.
The request workload is controlled and deterministic, not a production serving
trace. Python scheduling policies are active in the analytical runtime. ns-3 is
compiled in Docker but is not exposed as a runner backend. Roofline estimates are
not profiled kernels; passing scheduler tests does not validate the unresolved
Llama compute, units, or metric assumptions.
