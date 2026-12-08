# Next steps: correctness before broader claims

Verified scheduler work is recorded in [SCHEDULER_RESULTS.md](SCHEDULER_RESULTS.md):
197 full Docker tests and 43 separate scheduler tests passed; 16 compute/network
matrix runs succeeded. The existing 36 request-latency simulations show a
mean-latency benefit with worst-latency and makespan tradeoffs, not a universal
policy win or packet-level/hardware validation. The shared-target Python embedding
build repair and robust parsing of negative timing records do not resolve the
separate Llama model issues.

## Correctness priorities

1. **Audit TP4 compute accounting.** The archived Llama runs charge full-layer
   compute to each rank. Define and test per-rank sharding of FLOPs and memory
   traffic before regenerating quantitative results.
2. **Reconcile GQA arithmetic.** Projection FLOPs remain MHA-like despite
   GQA-aware parameter bytes. Hand-check both FLOPs and byte counts; TP/GQA
   correctness has not been established.
3. **Resolve units and metric boundaries.** Reconcile SI/binary bandwidth
   conventions with simulator serialization. Distinguish absolute KV completion
   timestamps from handoff durations and recompute derived claims.
4. **Repair sweep helpers before rerunning.** Fix prompt-parameter forwarding,
   output naming, and partial-run completeness checks; verify that outputs match
   requested inputs rather than mixing or accepting incomplete runs.
5. **Regenerate and review.** Preserve archived curves as exploratory, then rerun
   corrected workloads with provenance and explicit units. Reassess bandwidth
   knees, speedups, and vendor comparisons rather than carrying old conclusions
   forward. See [RESULTS.md](RESULTS.md) and [INFERENCE_STUDY.md](INFERENCE_STUDY.md).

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
- **Multi-dimensional hierarchical topologies.** The pinned analytical
  congestion-aware backend supports only one-dimensional topologies (it rejects
  2-D configs with `only support 1-dim topology`). ASTRA-sim represents real
  systems as hierarchies on its multi-dimensional backends (DGX-2 as
  `Switch_Switch`, a Cloud TPU pod as a `Ring_Ring` torus). Reproducing a fast
  intra-worker / slow inter-worker hierarchy, or a faithful per-vendor fabric,
  requires a multi-dimensional backend.

## Scope

- **Realistic concurrent requests.** The Llama workload is one batch with a bulk
  handoff; the separate scheduler study already has deterministic seven-request
  cases. Extend to realistic arrivals and repeated workloads before drawing
  serving-tail conclusions.
- **Packet-level scheduling validation.** Analytical Python network/compute
  policies are active; see [SCHEDULER_RESULTS.md](SCHEDULER_RESULTS.md). ns-3 is
  compiled but not exposed as a runner backend. Packet-level queueing and
  hardware behavior remain unverified; priority metadata alone is not evidence
  of a packet-level benefit.

## Verification a follow-on should keep

- Hand-check one transfer's serialization and latency against recorded units.
- Confirm within-group collectives and the cross-group KV handoff conserve bytes.
- Change exactly one variable per comparison and keep the workload trace fixed.
- Compare against a primary published measurement before calling any model
  calibrated; otherwise label it specification-derived or synthetic.

## Original implementation plan (historical reference)

The roadmap below preserves the original workload constraints, dependency rules,
and acceptance criteria for reference when extending or rebuilding the study.
Its statements about missing features, proposed files, and test counts describe
that earlier implementation stage, not current feature availability or a claim
that all work is complete. Use the correctness priorities above and
[SCHEDULER_RESULTS.md](SCHEDULER_RESULTS.md) for current status; the Llama analysis
in [INFERENCE_STUDY.md](INFERENCE_STUDY.md) remains historical and under review.

### 1. Establish the workload and modeling choices

The canonical parameters and byte calculations are in
[WORKLOAD_SPEC.md](WORKLOAD_SPEC.md): 80 layers, batch 4, 1024 input tokens,
16 total output tokens, BF16 KV and activations, and one non-overlapping batch.
The first output token comes from prefill; 15 incremental decode passes follow.
The prompt KV handoff is 1.25 GiB total, split into four 320 MiB shards.

Write your hypothesis and reasoning yourself in [INFERENCE_STUDY.md](INFERENCE_STUDY.md).
You still need to choose and document synthetic compute durations, layer operation
boundaries, collective placement/payloads, and collective implementation. Freeze
those choices before comparing networks. Weight precision is initially reference
metadata; do not derive hardware-dependent execution times from it.

Develop with the tiny case: one layer, one sequence, 16 input tokens and two total
output tokens (one prefill token plus one decode pass). This has 65,536 KV bytes
in total, or 16,384 bytes per matching pair. It is a correctness check, not a
second workload to mix into the reported study.

**Done when:** you can calculate the tiny and study-case payloads by hand and
identify all remaining timing/communication choices before implementation.

### 2. Add a new eight-rank generator

Suggested new file: `scheduler/workloads/disaggregated_prefill_decode.py`.
Keep the existing two-rank generator unchanged as a regression.

Build all eight rank traces with global event IDs, phase, batch/request identity,
layer index, and decode-step index. Extend
[the event model](../scheduler/speculative/event_model.py) and
[converter](../scheduler/tracegen/spec_to_chakra.py) to preserve needed metadata.
Use unique communication tags per transfer, batch, layer, and step; SEND and RECV
for the same transfer must share the tag and byte count.

Each prefill rank completes its compute/communication dependencies before sending
its cache shard. Each decode rank waits for its matching cache receive before
executing decode work. Subsequent decode steps must depend on previous step
completion, including required collectives. Keep dependencies rank-local and use
matched communication for cross-rank synchronization. Ensure a slow prefill shard
cannot let dependent global decode computation proceed before required data arrives.

**Done when:** the tiny workload emits eight nonempty traces, byte totals match
the specification, all communications pair correctly, and dependencies have no
local or cross-rank deadlocks.

### 3. Implement intra-worker communication

The current IR supports COMPUTE/SEND/RECV only. TP4 support needs a defined
communication schedule; merely naming four ranks a tensor-parallel group is not
sufficient. Choose one implementation and keep it constant across network runs:

- Explicit fixed-algorithm collectives: decompose a documented all-reduce into
  SEND/RECV steps within each four-rank worker. This can reuse the existing node
  types, but you must implement correct chunk bytes, synchronization, and tags.
- Native collective nodes: extend the IR, validation, Chakra conversion, runner,
  and scheduling adapter for collective type, payload, and group membership.
  Verify the pinned simulator's group configuration and argument requirements.

For either path, groups must be exactly {0,1,2,3} and {4,5,6,7}. Specify the
collective algorithm and distinguish a collective's logical input payload from
its total bytes transmitted over links. Model or explicitly neglect reduction
compute cost. Do not insert extra KV replication or inter-pool all-reduces.

The current symbolic compute adapter only knows existing event types and matched
point-to-point pairs. Audit it if adding collective nodes. A minimal first version
can fully specify compute ordering in the generator and use `--policy none`, after
verifying dependencies enforce the intended one-resource-per-rank contract. Freeze
that choice across runs; network-parameter sweeps must not also vary compute order.

**Done when:** a tiny TP4 collective completes on each group with expected traffic,
and later compute never starts before its required collective finishes.

### 4. Wire the runner and generic network configuration

Add a distinct CLI workload in [run.py](../scheduler/astra/run.py). Any example
name here is proposed, not an existing command. Pass the new generator's chosen
parameters explicitly and retain eight-rank completion/timing validation.

Create a generic eight-rank configuration only after the generator works. Keep the
same dimensions/collective settings initially and vary bandwidth or latency alone.
Current validation will correctly reject eight network ranks with the old two-rank
workload. Existing tests also assume most bundled presets have two ranks; update
that assumption when adding runnable eight-rank presets.

Add meaningful tests for: eight-rank round trips, total KV bytes, group isolation,
autoregressive ordering, invalid sharding/counts, and an actual tiny ASTRA run with
all eight completions. Existing tests must continue to pass. Add bounded timeout
handling to catch deadlocks. Preserve exact configs, provenance and trace hashes.

**Done when:** the new tiny workload completes in Docker and its event timeline
agrees with your hand-worked dependency diagram.

### 5. Add metrics with explicit boundaries

Use actual callback timestamps in `event_timing.csv`, not durations inferred from
rank totals or policy order. Extend exports with group/request/layer/token metadata
when needed, retaining compatibility with old workloads.

Record at least:

- Prefill group elapsed time: declared phase start boundary to the last required
  prefill completion across ranks 0–3.
- KV handoff elapsed time: first shard SEND start to the last required shard RECV
  completion. Bulk-transfer assumption must be explicit.
- Decode step duration: first required compute start to the last required completion
  across ranks 4–7 for that step. Define any token-output synchronization.
- Overall completion: last required workload completion.

If reporting TTFT, define request arrival and the first token's delivery/output
event, including whether prefill generates it. Time between output tokens is a
different quantity from a collective duration. Averages over a fixed deterministic
trace are not statistical evidence of tail latency under real arrival traffic.

**Done when:** known small callback timelines produce expected metrics, and every
reported number points to explicit events and units.

### 6. Freeze and sweep only networks

Generate one versioned workload/trace set, then reuse it for all scenarios. Either
add runner support to load it, or verify deterministic regeneration with hashes
of the event IR and all eight `.et` files. The present runner generates workloads
internally; reusable frozen-input support is still to be implemented.

Start with one generic topology and synthetic bandwidth/latency variations. The
previous five settings (50 GB/s, 500 ns baseline; 10/100 GB/s at fixed latency;
100/2000 ns at fixed bandwidth) can be used as sensitivity points after adaptation
to the eight-rank network. They are not specifications of the target chips.

Then study native-inspired network topologies separately. Preserve rank-role
placement and collective algorithm. If a topology requires changing the number of
system-config dimensions, document only those structural changes; hold compute
and memory semantics constant. Do not silently change rank placement, batching,
compute durations, or precision to favor a platform.

Implement a network-study comparison that requires identical workload hashes,
compute settings and simulator revision while allowing a declared set of network
changes. Keep the existing policy comparator's mismatch checks intact: it correctly
suppresses speedup ratios for changed hardware. `make benchmark` currently varies
compute policies and is not the new network sweep driver.

**Done when:** results are traceable, repeatable, and differ only in declared network
variables. Write conclusions and AI disclosure yourself before committing results.

### Optional later work

Overlapping batches, realistic arrivals, hardware-calibrated timing, memory-capacity
enforcement, and phase-aware routing remain future research, not implemented
network scheduling features. Network-DAG planning currently rejects nonzero arrivals.
Priority tags do not implement smart routing.
Choose and test an actual queue/path-selection policy before claiming a routing
improvement.

### Your first implementation session: the tiny handoff skeleton

Your first new file is `scheduler/workloads/disaggregated_prefill_decode.py`.
Implement a function returning an `EventTrace` for the development case. Start
with the existing COMPUTE/SEND/RECV event types, without simulator or vendor edits.

1. Draw four matching pairs: 0→4, 1→5, 2→6, 3→7.
2. On each prefill rank, add one compute event followed by a 16,384-byte SEND
   that depends on it. On each decode rank, add the matching RECV followed by
   one compute event that depends on that receive.
3. Assign globally unique event IDs and one unique matching tag per pair. Mark
   phases and document the tiny-case dimensions in trace parameters.
4. Write tests for eight nonempty ranks, exactly four SEND/RECV pairs, total SEND
   bytes of 65,536, correct sizes/destinations, and rank-local dependency ordering.
   Check JSON round-trip and `trace.validate()` using the existing test patterns.

This first skeleton contains 16 events. It only checks handoff wiring; it is not
complete TP4 computation and has no group synchronization yet. Complete step 3's
collectives and full group readiness before presenting it as the study workload.
Then extend the generator with layer and decode-step loops and metadata.

Native topology emulation and vendor presets come after one generic end-to-end
run succeeds. The existing 115-test result covers the old implementation, not
these planned features. Student implementation and conclusions remain your work.
