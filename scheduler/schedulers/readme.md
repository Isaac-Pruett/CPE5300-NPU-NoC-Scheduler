# Compute schedulers

These policies order ready compute events offline before ASTRA executes a trace.
They do not arbitrate network links.

- `fifo`: admission order.
- `sjf`: shortest compute duration first, with FIFO ties.
- `ljf`: longest compute duration first, with FIFO ties.
- `app-layer-criticality`: decode before prefill, then unlabeled tasks, with FIFO
  ties. Explicit task priorities take precedence over phase-derived defaults.

`PrioHeapOnFIFO` is a reusable helper, not a discoverable policy. The application
phase policy operates on compute events directly and needs no network metadata
bridge. Network timestamp-based aging is no longer supported.

`discover_schedulers()` loads concrete `Scheduler` subclasses from public modules
in this package without instantiating them. Module names become hyphenated policy
names unless a class defines its own `policy_name`. A class-local
`discoverable = False` excludes helpers without excluding their subclasses.
Discovered constructors must accept no arguments; policy names must be unique,
lowercase hyphenated identifiers other than the reserved name `none`.

`Task.estimated_cost` is the event's compute duration in microseconds. Tasks no
longer carry network byte-cost overrides or link enqueue/selection timestamps.
