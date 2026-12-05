# Architecture and model boundaries

## Planned target versus implemented baseline

The agreed target is eight ranks: one TP4 prefill worker (0–3) and one TP4 decode
worker (4–7), connected by explicit KV-cache handoffs. Workload and compute stay
fixed while network parameters vary. The synthetic generator and runner are now
implemented, with a tiny end-to-end run validated on `generic_8rank`. Full study
validation, phase metric extraction, and frozen-input network sweeps remain; see
[the implementation plan](NEXT_STEPS.md) and [hardware requirements](HARDWARE_MODELING.md).

The planned laptop-scale workload and its development case are specified in
[WORKLOAD_SPEC.md](WORKLOAD_SPEC.md). No 70B model is loaded during simulation.

The sections below describe the current code. Its event IR has COMPUTE, SEND and
RECV operations; it does not encode native group collectives. The disaggregated
generator implements TP4 rings explicitly using SEND/RECV dependencies and fixes
per-rank compute order (`--policy none`).

## Implemented workloads

| CLI workload                   | Resources and behavior                                                    | Role in this project                                         |
| ------------------------------ | ------------------------------------------------------------------------- | ------------------------------------------------------------ |
| `prefill-decode`               | Two stages; one prefill pass and sequential decode passes                 | Existing two-rank regression; not the planned 4P/4D workload |
| `disaggregated-prefill-decode` | Eight ranks, TP4 workers, explicit rings and bulk KV handoff              | Tiny case validated; full network study remains              |
| `prefill-decode-many`          | Independent request sources, shared final destination; requests + 1 ranks | Runtime policy contention experiments                        |
| `speculative`                  | Draft on rank 0; verify once on rank 1                                    | Separate draft/verify regression                             |
| `policy-demo`                  | Independent long/short tasks with communication dependencies              | Controlled compute-ordering comparison                       |

The [prefill/decode generator](../scheduler/workloads/prefill_decode.py) uses
1,000 us of prefill compute per rank, 100 us per decode step per rank, 1 MiB of
prefill activations, 4 KiB of decode activations, and 4-byte token feedback.
The default is one prefill pass followed by four additional decode passes.
These durations and byte counts are synthetic inputs, not profiler measurements.

```mermaid
sequenceDiagram
    participant A as Accelerator A / stage 0
    participant B as Accelerator B / stage 1
    Note over A: Prefill or decode compute
    A->>B: Activations for this step
    Note over B: Compute the same phase
    B->>A: Token feedback (4 bytes)
    Note over A: Feedback releases next step
```

Both ranks execute both phases. This is not disaggregated inference with dedicated
prefill/decode servers and KV-cache migration. One sequential request provides
little competing traffic; it cannot establish a contention-policy improvement.
The speculative example is separate, and `accepted_tokens` is metadata rather
than a simulated rejection/rollback loop.

## Execution pipeline

```mermaid
flowchart TD
    A[Workload generator] --> B[Validated event graph]
    B --> C[Preserve workload dependencies and arrivals]
    C --> D[Chakra traces]
    E[Validated configuration snapshot] --> F[Patched ASTRA-sim]
    D --> F
    F --> J[Runtime compute-ready policy or native compute]
    J --> G[Independent analytical network policy]
    G --> H[Completion and event callbacks]
    H --> I[Summary, event CSV, transitions, Gantt]
```

[EventTrace](../scheduler/speculative/event_model.py) validates local dependency
DAGs and matched SEND/RECV operations. [The converter](../scheduler/tracegen/spec_to_chakra.py)
preserves dependencies, phase labels, and arrival attributes in per-rank Chakra
traces. [The runner](../scheduler/astra/run.py) snapshots configuration, executes
ASTRA, and requires completion and complete event observations before success.

## Independent compute and network policies

`--policy` selects arrived, dependency-ready compute events in the patched ASTRA
runtime using automatically discovered [schedulers](../scheduler/schedulers/).
Whole compute events are non-preemptive; SJF/LJF use supplied durations.
`--policy none` leaves compute scheduling native. The runner preserves workload
dependencies and arrivals rather than imposing offline policy-order edges.
Both Python runtime adapters recreate the scheduler and candidate Tasks at each
decision from the current snapshot. Policy state does not persist across
decisions; persistent aging, time slicing, and preemption are not implemented.

`--network-policy` independently selects analytical link arbitration. FIFO (the
default) stays native; non-FIFO uses the Python bridge and requires the
congestion-aware backend. Congestion-unaware accepts only FIFO network policy.
Both axes use `--list-policies` names; `none` is compute-only. The system JSON's
`scheduling-policy` still controls ASTRA collective scheduling separately.
This bridge does not implement detailed NoC routers or preemption.

Rebuild with `docker compose build` for the compute-policy, transfer-phase, and
analytical Python scheduler patches; source bind mounts cannot update binaries.
A many-request run from the repository root is:

```bash
docker compose run --rm scheduler python -m astra.run \
  --workload prefill-decode-many --requests-num 7 \
  --config-dir generic_8rank --policy sjf --network-policy fifo --timeout 30
```

The batch runner accepts the Cartesian product of `--compute-policies` and
`--network-policies`, defaulting to all discovered compute policies × FIFO network:

```bash
docker compose run --rm scheduler python -m experiments.compare_schedulers \
  --workload prefill-decode-many --config-dir generic_8rank \
  --compute-policies none fifo sjf --network-policies fifo sjf \
  --output-dir results/raw/many-policy-matrix -- --requests-num 7
```

The default experiment configuration remains `h100_sxm_pair`; the seven-request
workload needs eight ranks. Pair-labelled directories and `batch.json` retain
both policy axes and implementation metadata. Summaries identify compute as
`astra_ready_queue` (or `native` for `none`) and network as `python` only for
non-FIFO congestion-aware arbitration (otherwise `native`). Trace parameters
record `scheduling_policy` and `compute_scheduling_mode=runtime` (or `native`).
Comparison ignores only known policy metadata, not changed workload parameters;
changing either policy axis alone does not suppress speedup ratios.
For a controlled network study, keep the compute policy and workload fixed.

## Configuration and hardware abstraction

[configuration.py](../scheduler/astra/configuration.py) accepts a bundled preset
name or custom directory containing `network.yml`, `system.json`, and
`remote_memory.json`. Optional `profile.json` describes assumptions. Inputs are
validated, held as exact bytes, saved with each run, and hashed in its summary.
The rank count must match the workload.

The default `two_rank` has two directly connected endpoints, 50 GB/s link
bandwidth, and 500 ns latency. `FullyConnected`, `Ring`, and `Switch` are recognized;
`Mesh2D` is not. A two-node ring is rejected for congestion-aware runs. Singleton
FullyConnected is supported by the checked-in patch for compute-only experiments.

Complete presets are `two_rank`, `h100_sxm_pair`, `tpu_v3_pair`,
`ethernet_100g_pair`, `jalapeno_experimental`, `jetson_orin_nano`, and `generic_8rank`.
Jetson has one endpoint, `generic_8rank` has eight, and the others have two.
`generic_8rank` is idealized FullyConnected, not a shared switch: sources may use
distinct links to the same destination. Many requests sharing that destination
do not guarantee shared-link contention or network-policy speedups; verify
overlapping traffic on the same modeled link.
Incomplete drafts were moved to `scheduler/astra/config_drafts/` and are not
selectable presets. Device-inspired names do not establish
calibration. With roofline disabled, trace durations determine computation;
changing peak performance or memory bandwidth does not rescale those durations.
See [the reference](../scheduler/README.md) for preset-specific assumptions.

## What the timestamps mean

[event_timing.py](../scheduler/astra/event_timing.py) validates actual simulator
ready/start/end callbacks for every event. Ready includes release satisfaction
and any legacy offline policy-added dependencies; start is dispatch; end is the
completion callback.
The recorded clock period converts cycles to microseconds. Current patched builds
use 1 ns per tick, but analysis should use the recorded value.

`event_timing.csv` includes phase, event name, cycles, converted timestamps,
`queue_wait_us`, `execution_us`, and declared arrival time. `timesteps.json` groups
transitions; its arrival entries come from declared releases while readiness,
start, and end come from observations. This export is not interactive stepping.

SEND completion is not assumed delivery. RECV execution intervals can include
waiting. Overall completion is the maximum rank completion time, not the sum.
Do not sum overlapping event durations to calculate elapsed phase time.

Gantt charts visualize these intervals, including overlapping RECV sublanes.
The plotting event cap limits the display, not saved telemetry. Missing timing
cannot be reconstructed from aggregate rank totals: rerun older experiments.

General inference TTFT, token indices,
request identities, and automatic per-token summaries are not implemented.
For the current one-request study, derive explicitly defined phase intervals
from event names and CSV timestamps. The planned TP4 workers need group-level
phase boundaries and a new metric extractor described in [next steps](NEXT_STEPS.md).

## Limits and source map

The model contains no detailed NoC routers, virtual channels, flits, protocol
packet overheads, calibrated KV-cache traffic, or real LLM kernel execution.
The CPU Transformer profiler and formula-based speculation sweep are separate
workflows and do not supply the current synthetic workload's timings.

| Concern                         | Source                                                    |
| ------------------------------- | --------------------------------------------------------- |
| Configuration contracts         | [configuration.py](../scheduler/astra/configuration.py)   |
| Event contracts                 | [event_model.py](../scheduler/speculative/event_model.py) |
| Simulation lifecycle            | [run.py](../scheduler/astra/run.py)                       |
| Policy discovery                | [discovery.py](../scheduler/schedulers/discovery.py)      |
| Timing validation               | [event_timing.py](../scheduler/astra/event_timing.py)     |
| Policy result comparison        | [compare_results.py](../scheduler/compare_results.py)     |
| Gantt charts                    | [plot_timeline.py](../scheduler/plot_timeline.py)         |
| Behavioral and simulator checks | [tests](../scheduler/tests/)                              |
