# How this project works

Updated November 16, 2026 against the implementation at `6506ca5`.
Start here for the architecture, then use [the command guide](scheduler/README.md),
[the roadmap](NEXT_STEPS.md), [the implementation checklist](WORK_PLAN.md), and
[the research questions and reading guide](RESEARCH_GUIDE.md).

## The research goal and today's result

The proposed research question is: **when prefill and decode work share resources,
can phase-aware scheduling reduce token latency while preserving throughput and
keeping prefill waiting time bounded?** The project needs to select whether that
policy controls compute, endpoint transmission, or NoC router arbitration.

Today the repository is a working synthetic workload and simulation framework.
It can compare **offline FIFO and shortest-job-first (SJF) compute ordering** and
select validated hardware configurations. It has not implemented phase-aware
network arbitration, multi-request arrivals, or per-token latency measurement.
The existing policy demo demonstrates that compute ordering can unlock overlap;
it does not establish an improvement in a real accelerator's NoC.

## The three workloads

| CLI workload | What the graph models | What it establishes |
| --- | --- | --- |
| `prefill-decode` | One request through two pipeline stages; both ranks execute prefill and decode | Dependency and communication baseline |
| `speculative` | Rank 0 drafts K tokens; rank 1 verifies once and sends feedback | One synthetic draft/verify iteration |
| `policy-demo` | Independent long and short compute tasks; the short task unlocks remote work | A controlled FIFO/SJF scheduling difference |

In `prefill-decode`, rank 0 computes, sends activations, and waits while rank 1
computes and returns a 4-byte token. That feedback releases the next step.
Prefill produces the initial token; `--decode-tokens 4` adds four further tokens.
The defaults are 1,000 microseconds of prefill compute and 100 microseconds of
decode compute **per rank**, with 1 MiB and 4 KiB activation messages. These are
chosen inputs, not timings or payloads measured from an LLM.

```mermaid
sequenceDiagram
    participant R0 as Rank 0 / pipeline stage 0
    participant R1 as Rank 1 / pipeline stage 1
    Note over R0: Compute one prefill or decode step
    R0->>R1: Activations
    Note over R1: Compute the same phase
    R1->>R0: Sampled-token feedback (4 bytes)
    Note over R0: Next autoregressive step may start
```

The speculative graph is separate: draft compute and verification have explicit
costs. `accepted_tokens` is metadata only; changing it does not model acceptance,
rejection, rollback, or subsequent iterations. The estimate sweep is also a
separate formula-based experiment, not an ASTRA-sim measurement.

## What happens in a simulation run

1. `astra/run.py` selects a workload generator and builds an `EventTrace`.
   `Event` describes COMPUTE, SEND, or RECV operations, rank, dependencies,
   duration or payload, communication tag, and optional phase.
2. Validation checks the rank-local dependency graphs and matches SEND/RECV
   pairs by source, destination, tag, and bytes. Cross-rank work is connected
   through communication rather than direct cross-rank dependency IDs.
3. With `--policy fifo` (default) or `--policy sjf`, `apply_schedule()` adds
   dependencies to serialize compute on one non-preemptive resource per rank.
   `--policy none` preserves the generator's dependency graph.
4. `astra/configuration.py` resolves and validates the selected config, checks
   its rank count against the trace, and holds the exact input bytes in memory.
5. `tracegen/spec_to_chakra.py` writes one Chakra `.et` file per rank. It preserves
   dependencies and phase metadata and maps readable tags to numeric tags.
6. The runner saves the config snapshot and invokes the selected ASTRA analytical
   backend. A congestion-aware backend models contention at an analytical level;
   the congestion-unaware backend omits contention modeling.
7. The runner checks completion for every rank and records rank timing in
   `summary.json`. `compare_results.py` compares compatible completed runs and
   optionally plots maximum rank completion cycles.

See [the flowcharts](flowcharts.md) for the implemented and proposed paths.

## Three scheduling controls to keep separate

| Control | Where it acts | Current behavior |
| --- | --- | --- |
| Python `--policy fifo/sjf/none` | Compute dependencies before simulation | Implemented; changes compute order where the graph offers choices |
| `system.json` `scheduling-policy` | ASTRA system-layer collective scheduling | Bundled baseline uses `LIFO`; this is separate from Python FIFO/SJF |
| Phase-aware endpoint/router policy | Queue serving competing network messages or flits | Not implemented |

The offline adapter traverses dependencies and matched communication edges
symbolically. Placement in its order is not a measured completion time. Each
selection constructs a fresh scheduler with the eligible tasks, so it does not
retain aging, arrivals, or time-slice state. SJF uses the supplied compute duration;
that known-duration assumption must be considered when comparing it with a real
online scheduler. Communication operations are not directly prioritized.

`phase` survives into Chakra, and the converter writes `comm_priority` (default
0), but these attributes do not currently implement a phase-aware network policy.
Adding a label or changing the collective setting cannot substitute for wiring
metadata into the queue whose service order the experiment intends to change.

## How hardware configuration works

The selectable presets are `two_rank`, `h100_sxm_pair`, `tpu_v3_pair`,
`ethernet_100g_pair`, and `jalapeno_experimental`. All currently model two endpoints.
A preset changes network/system inputs; its name does not make it a calibrated
model of a commercial chip, board, pod, or wafer-scale network.

In [configuration.py](scheduler/astra/configuration.py):

- `available_configs()` lists directories containing all three required files:
  `system.json`, `network.yml`, and `remote_memory.json`.
- `resolve_config_dir()` resolves a bare bundled name independently of the working
  directory; other paths are relative to the process directory (or absolute).
- `load_config()` validates JSON/YAML, dimensions, numeric inputs, rank count,
  fixed-duration compute settings, and supported topology names. It accepts
  `FullyConnected`, `Ring`, and `Switch`; **`Mesh2D` is not accepted**. A two-node
  ring is rejected for the congestion-aware backend.
- `HardwareConfig.write_to()` saves the validated bytes. `summary()` records
  provenance and SHA-256 hashes. Optional `profile.json` stores assumptions and
  sources and is included in the snapshot.

`roofline-enabled` must be `0`. Compute time comes from workload durations;
changing `peak-perf` or `local-mem-bw` does not rescale those durations. Default
`two_rank` links use 50 GB/s and 500 ns; these are synthetic assumptions.
The Jalapeño preset also uses placeholder values. The complete preset table and
source caveats are in [the command guide](scheduler/README.md).

To study on-chip tiles or more ranks, first define the mapping and backend.
Generalize the workload generators and audit rank-dependent code/tests together.
Changing `npus_count` alone will fail the current two-rank workloads' validation.
A packet/flit model needs explicit integration; it is not obtained by renaming a
topology or choosing a chip-inspired preset.

## Run and inspect the framework

Run from the repository root with Docker running:

```bash
docker compose build
make configs
make test
make simulate
make speculative
make policy-demo POLICY_DEMO_DIR=results/raw/policy-demo-review
make simulate CONFIG_DIR=h100_sxm_pair
```

Choose a new `POLICY_DEMO_DIR` for each repetition; runs refuse to overwrite
existing output directories. Docker mounts `scheduler/` at `/workspace/scheduler`.
Source edits are available immediately; dependency/simulator edits require a
rebuild. No host Python environment is required.

Each run saves `events.json`, `workload.<rank>.et`, exact config copies,
`simulator.log`, and `summary.json` under `scheduler/results/raw/`. Check
`status: completed` and both rank records. Failures during simulator execution
retain a failed summary and logs. Input validation errors can occur before a run
directory is created.

Overall completion is **maximum rank completion cycles**, not the sum. Compute
cycles and exposed communication are simulator statistics; exposed communication
can include waits. They are not TTFT, per-token latency, link utilization, or host
runtime. The comparator suppresses speedup ratios for known mismatches in workload,
backend, revision, rank count, or saved simulator configuration.

`tests/test_policy_demo.py` already contains an actual ASTRA integration test,
and `tests/test_configuration.py` checks presets across both backends when the
binaries are available. These tests skip their simulator-dependent cases when
binaries are absent. Other tests cover encoding, scheduling, validation, and
comparison behavior.

## Where to read or change the code

| Purpose | Files |
| --- | --- |
| Event fields and graph invariants | `scheduler/speculative/event_model.py` |
| Prefill/decode and policy demo graphs | `scheduler/workloads/prefill_decode.py`, `scheduler/workloads/policy_demo.py` |
| Draft/verify graph | `scheduler/speculative/speculative_decode.py` |
| Policy selection and simulation lifecycle | `scheduler/astra/run.py` |
| FIFO/SJF/task abstractions | `scheduler/schedulers/` |
| Hardware resolution, validation, snapshots | `scheduler/astra/configuration.py`, `scheduler/astra/configs/` |
| Chakra encoding | `scheduler/tracegen/spec_to_chakra.py` |
| Comparison and chart | `scheduler/compare_results.py` |
| CPU profiling and separate estimate sweep | `scheduler/profile_workload.py`, `scheduler/experiments/sweep_speculation.py` |
| Existing checks to extend | `scheduler/tests/` |

The next useful implementation is request/token identity followed by mixed
requests, actual event timing, and enforced arrivals. The next research decision
is which resource the policy will control. [NEXT_STEPS.md](NEXT_STEPS.md) gives the
milestones; [RESEARCH_GUIDE.md](RESEARCH_GUIDE.md) gives questions and papers for
making that decision.
