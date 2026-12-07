AI was heavily used in this directory to patch astra-sim with some features & integrations we needed.

# Simulator patches

The Docker build applies the runtime-policy simulator patches to the pinned ASTRA/analytical sources:

- `analytical-single-endpoint.patch` allows singleton dimensions only for
  FullyConnected topologies, including a one-device topology.
- `astra-event-timing.patch` exposes ready, start, and end timestamps through
  per-rank logs when `ASTRA_EVENT_TIMING_DIR` is set. With the arrivals patch,
  ready timestamps are recorded only after dependencies and arrival constraints
  are satisfied.
- `astra-arrivals.patch` releases events at `arrival_us` without synthetic work.
- `astra-compute-policy.patch` selects dependency-ready, arrived compute events at
  runtime (`--policy`, independently of network scheduling); `none` uses native
  compute. Selection respects available CPU/GPU resources and leaves native
  communication resource handling intact.
- `astra-transfer-phase.patch` carries the original Chakra SEND `phase` through
  the request into analytical chunks; scheduling metadata is not inferred from
  communication tags.
- `astra-shared-python-embedding.patch` declares Python headers and interpreter
  linkage on the shared ASTRA target so ns-3 can compile the runtime compute hook,
  rather than relying on dependencies declared only by the analytical wrapper.
- `analytical-python-scheduler.patch` enables Python analytical link arbitration
  (`--network-policy`). FIFO stays native; non-FIFO requires congestion-aware.
  The selector receives pending chunk sizes and phases and returns a queue index;
  phase metadata is retained across hops. Invalid selector results or Python
  errors abort rather than silently falling back to FIFO.

Both policy axes use discovered scheduler names; `none` is compute-only. Summaries
record each policy and its implementation, and trace parameters record runtime or
native compute mode. Both Python adapters recreate the scheduler and candidate
Tasks for each decision snapshot; policy state/aging does not persist between
decisions, and scheduling is not preemptive. This is analytical link arbitration,
not detailed NoC routing. The FullyConnected `generic_8rank` preset does not
guarantee shared-link contention merely because requests share a destination.

The runtime hooks share an embedded Python interpreter. Their CMake changes
require Python 3.12 development/embedding support. Direct simulator invocation
uses `ASTRA_COMPUTE_POLICY` (`none` for native compute), `ASTRA_NETWORK_POLICY`
(`fifo` for native link arbitration), and `ASTRA_SCHEDULER_PATH` for Python policy
imports. Runtime compute selection also requires `ASTRA_POLICY_EVENTS`.

## Tag-based phase-aware patches

The directory also contains tag-based phase-aware patches, distinct from the
runtime Python network-policy path:

- `astra-phase-aware-frontend.patch` maps communication tags at or above
  `1000000` to analytical chunk priority 1; other tags receive priority 0.
- `astra-phase-aware-analytical.patch` adds chunk priorities and native
  highest-priority-first link arbitration. After four consecutive high-priority
  selections while lower-priority traffic waits, it serves the oldest
  lowest-priority waiting chunk. Unlike the snapshot-based Python adapters,
  this implementation retains a per-link aging counter.
- `astra-ns3-phase-aware-pg.patch` maps tags at or above `1000000` to ns-3 priority
  group 1 and other tags to group 3. This mapping is enabled by default;
  `ASTRA_NS3_PHASE_AWARE=0` forces uniform group 3 for a FIFO baseline. It is not
  the Python `--network-policy` analytical selector.

The tag-based analytical patches and `analytical-python-scheduler.patch` modify
the same chunk/link interfaces and arbitration code; they are alternative
implementations, not patches to stack unchanged. The tag-based frontend also
overlaps the chunk construction changed by `astra-transfer-phase.patch`.

Rebuild with `docker compose build` after changing simulator patches.
