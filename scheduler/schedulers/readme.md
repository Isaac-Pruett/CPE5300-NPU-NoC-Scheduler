# Schedulers

Written by hand, except for ./discovery.py, which is a helper module.

Used at network router level, and at compute level, if configured. Wired into astra-sim via FFI (embedded python interpreter in the C++ source patches).

- `fifo`: admission order.
- `sjf`: shortest compute duration first, with FIFO ties.
- `ljf`: longest compute duration first, with FIFO ties.
- `app-layer-criticality`: decode before prefill, then unlabeled tasks, with FIFO
  ties. Explicit task priorities take precedence over phase-derived defaults.

`PrioHeapOnFIFO` is a reusable helper, not a discoverable policy. The application
phase policy operates on compute events directly and needs no network metadata
bridge. Network timestamp-based aging is no longer supported.
