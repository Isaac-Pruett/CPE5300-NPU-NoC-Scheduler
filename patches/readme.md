# Simulator patches

The Docker build applies the simulator patches to the pinned ASTRA/analytical sources:

- `analytical-single-endpoint.patch` allows a one-device FullyConnected topology.
- `astra-event-timing.patch` exposes dependency-ready, start, and end timestamps.
- `astra-arrivals.patch` releases events at `arrival_us` without synthetic work.

- `astra-compute-policy.patch` selects dependency-ready compute events at runtime
  (`--policy`, independently of network scheduling); `none` uses native compute.
- `astra-transfer-phase.patch` carries transfer phase metadata to the backend.
- `astra-shared-python-embedding.patch` declares Python headers and interpreter
  linkage on the shared ASTRA target so ns-3 can compile the runtime compute hook,
  rather than relying on dependencies declared only by the analytical wrapper.
- `analytical-python-scheduler.patch` enables Python analytical link arbitration
  (`--network-policy`). FIFO stays native; non-FIFO requires congestion-aware.

Both policy axes use discovered scheduler names; `none` is compute-only. Summaries
record each policy and its implementation, and trace parameters record runtime or
native compute mode. Both Python adapters recreate the scheduler and candidate
Tasks for each decision snapshot; policy state/aging does not persist between
decisions, and scheduling is not preemptive. This is analytical link arbitration,
not detailed NoC routing. The FullyConnected `generic_8rank` preset does not
guarantee shared-link contention merely because requests share a destination.

Rebuild with `docker compose build` after changing simulator patches.
