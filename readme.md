# Prefill/decode interconnect study

**Planned research question:** How do network bandwidth, latency, and topology
affect KV-cache handoff and decode timing for a fixed eight-chip 4P/4D workload?

Ranks 0–3 will form one TP=4 prefill worker; ranks 4–7 will form one TP=4 decode
worker. Workload, compute durations, collective algorithm and placement stay
fixed while network settings vary. Target network families are Rubin, MI455X,
Ironwood, and Jalapeño, subject to verified modeling assumptions.

**Implementation status:** the eight-chip disaggregated workload is not built yet.
The runnable `prefill-decode` example remains a two-rank pipeline where both ranks
execute both phases. `make simulate` below runs that existing regression.

The accepted laptop-scale study uses 80 layers, batch 4, 1024 input tokens,
16 total output tokens, BF16 KV/activations, and one batch. These are simulated
operations; the laptop does not load a 70B model. See the workload specification
for development-sized checks and remaining implementation decisions.

## Start here

- [Documentation overview and current status](docs/readme.md)
- [Fixed laptop-scale workload](docs/WORKLOAD_SPEC.md)
- [Architecture and model boundaries](docs/ARCHITECTURE.md)
- [Experiment procedure and next steps](docs/NEXT_STEPS.md)
- [Hardware targets and accuracy requirements](docs/HARDWARE_MODELING.md)
- [Detailed command reference](scheduler/README.md)
- [Student-authored inference testing notes](docs/INFERENCE_STUDY.md)

From this repository root, with Docker running:

```bash
docker compose build
make test
make simulate
```

Builds, Python tools, and simulations run inside Docker. Source and results stay
on the host through the scheduler bind mount. A new run saves configurations,
traces, a summary, event timestamps, and a Gantt chart under
`scheduler/results/raw/`. The student reported all 115 tests passing on November
29, 2026. That validates tested behavior, not hardware calibration or the outcome
of the proposed bandwidth/latency study.

Compute-policy and speculative-decoding demos remain available as supporting
experiments. `make benchmark` defaults to the H100-inspired `policy-demo`
comparison. Phase-aware network scheduling remains future work.
