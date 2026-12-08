# Scheduler results: average latency is not the whole outcome

## Finding

In the December 6, 2026 synthetic shared-switch sweep, application-layer-criticality
network scheduling improved mean request latency in **11 of 12 cases** and tied
FIFO in one. However, it worsened the slowest request's latency in **7 cases** and
makespan in **8 cases**. This is an average-latency versus worst-request/completion
time tradeoff, not a universal policy improvement.

These are deterministic ASTRA analytical simulations, not hardware measurements,
production serving traces, or calibrated Llama inference timings. This study uses
fixed synthetic compute budgets and is separate from the exploratory Llama
roofline sensitivity study in [RESULTS.md](RESULTS.md).

## Method

- Workload: `prefill-decode-many`, seven independent request chains and four
  decode steps per request; eight ranks in total.
- Fabric: `switch_8rank`, configured bandwidth 50 per direction and 500 ns per
  link, using the congestion-aware **analytical** backend. The configuration
  labels bandwidth GB/s; its exact SI/binary conversion is not calibrated here.
  Relative policy comparisons keep this configuration unchanged.
- Compute policy: FIFO, held fixed.
- Network policies: FIFO, SJF, and `app-layer-criticality`.
- Twelve cases × three policies = **36 simulations**. Within each case, workload,
  hardware, and arrivals are identical across policies. All cases, including ties
  and regressions, are retained.
- Policies arbitrate analytical link queues using ready candidates. This is not
  evidence of packet-level switch-buffer behavior or smart routing. Although the
  image also builds ns-3, these experiments do not use it.

The case definitions below use MiB = 2^20 bytes. Compute values are the generator's
fixed per-request phase budgets, not roofline-derived measurements.

| Case family | Prefill payload | Decode payload | Prefill / decode compute (µs) | Request arrival intervals (µs) |
| --- | ---: | ---: | ---: | --- |
| Small decode | 64 MiB | 0.25 MiB | 1,000 / 100 | 0, 250, 1,000 |
| Large decode | 0.25 MiB | 64 MiB | 1,000 / 100 | 250, 1,000, 2,000 |
| Fast compute, large decode | 0.25 MiB | 64 MiB | 10 / 10 | 250, 500, 1,000 |
| Equal size | 8 MiB | 8 MiB | 100 / 10 | 50, 250, 500 |

## Metric boundaries

All reported times come from simulator callbacks. Lower is better.

| Metric | Definition |
| --- | --- |
| Mean request latency | Mean of final decode feedback receipt minus request arrival |
| Worst request latency | Maximum of that same arrival-to-final-feedback duration over seven requests |
| Makespan | Maximum rank completion timestamp, measured from simulation time zero |

Worst latency and makespan are not interchangeable: requests arrive at different
times. The worst request is an observed maximum, **not a population p99 estimate**.
Prefill-feedback latency is a synthetic milestone, not measured model TTFT.

Percent change is `100 × (policy / FIFO − 1)` within the same case. Negative values
are improvements. Counts below use a tie tolerance of 1e-6 percentage points.

## Results across all cases

| Network policy | Metric | Improved | Tied | Worsened | Change range vs FIFO |
| --- | --- | ---: | ---: | ---: | ---: |
| SJF | Mean latency | 3 | 5 | 4 | −10.93% to +3.50% |
| SJF | Worst latency | 3 | 8 | 1 | −12.82% to +2.68% |
| SJF | Makespan | 4 | 8 | 0 | −6.51% to 0.00% |
| App-layer-criticality | Mean latency | 11 | 1 | 0 | −23.93% to 0.00% |
| App-layer-criticality | Worst latency | 4 | 1 | 7 | −12.82% to +14.77% |
| App-layer-criticality | Makespan | 3 | 1 | 8 | −6.51% to +14.03% |

![Mean latency, worst latency, and makespan across all twelve cases](results/request-latency-20261206/latency_tradeoffs.png)

### Example: improvement across all three metrics

Small-decode transfers with requests arriving every 250 µs:

| Network policy | Mean latency (ms) | Worst latency (ms) | Makespan (ms) |
| --- | ---: | ---: | ---: |
| FIFO | 13.752 | 14.202 | 14.802 |
| SJF | 12.250 | 12.576 | 13.838 |
| App-layer-criticality | 12.250 | 12.576 | 13.838 |

Both alternatives reduce mean latency by 10.93%, worst latency by 11.45%, and
makespan by 6.51% relative to FIFO.

### Example: a mean-latency gain with a worst-request penalty

Equal-size transfers with requests arriving every 50 µs:

| Network policy | Mean latency (ms) | Worst latency (ms) | Makespan (ms) |
| --- | ---: | ---: | ---: |
| FIFO | 5.118 | 5.437 | 5.737 |
| SJF | 5.118 | 5.437 | 5.737 |
| App-layer-criticality | 3.894 | 6.240 | 6.540 |

Phase-aware scheduling reduces mean latency by 23.93%, but increases worst latency
by 14.77% and makespan by 14.00%. Reporting only the mean would hide this cost.
These observations alone neither prove starvation nor establish fairness under
unbounded arrivals.

## Supporting compute/network policy matrix

A separate run compared FIFO, SJF, LJF, and app-layer-criticality on both axes
(**16 policy pairs**). It used `prefill-decode-many`, `switch_8rank`, seven
requests, 250 µs arrival intervals, four decode steps, and the generator's default
compute/payload settings—not the twelve-case latency sweep above.

| Compute policy | Completion cycles for each of the four network policies |
| --- | ---: |
| FIFO | 10,841,062 |
| LJF | 10,841,062 |
| SJF | 11,149,670 |
| App-layer-criticality | 11,149,670 |

All pairs completed; the batch reported no comparability warnings. Network policy
did not change makespan in this particular case. SJF and phase-aware compute took
2.85% more cycles than FIFO. This does not show that network policy never matters:
the latency sweep deliberately tests different traffic and compute conditions.

The local matrix artifacts are under
`scheduler/results/raw/20261206T200017.229045Z-h100-all-policies/`.
The inherited `h100-all-policies` directory suffix is a driver label; the explicit
configuration override was `switch_8rank`, not a calibrated H100 system.

## Build and validation work

The merged Dockerfile initially failed to build ns-3 because the shared ASTRA
library compiles `Workload.cc`, which embeds Python, but Python include/link
requirements had only been declared by the analytical wrapper. The
`astra-shared-python-embedding.patch` declares `Python3::Python` on the shared
target so ns-3 compiles and links too.

Timing-parser validation was also repaired: duplicate/unknown records, malformed
fields, nonpositive/inconsistent clock periods, and missing telemetry now fail
explicitly rather than being accepted or producing division by zero.

Observed validation during this work:

- `docker compose build`: passed, including ns-3 compilation/linking.
- `make test`: **197 tests passed** after the parser fixes.
- Separate scheduler regression run: **43 tests passed** across compute policy,
  network policy, runtime CLI, scheduling, and selector modules. These are a
  targeted rerun, not 43 additional unique tests beyond the full suite.
- Simulations: 16/16 policy pairs and 36/36 latency cases completed.
- Saved latency comparison: checked all 36 unique case/policy combinations;
  archived provenance confirms successful summaries and 1 ns clocks.

Building ns-3 is not a claim that its runtime behavior was exercised by these
analytical experiments.

## Reproduce

From the repository root:

```bash
docker compose build && make test
docker compose run --rm scheduler python -m experiments.request_latency --timeout 30
```

Each sweep creates a new timestamped directory under `scheduler/results/raw/`.
For a quick reproduction of the tradeoff example:

```bash
docker compose run --rm scheduler python -m experiments.request_latency \
  --cases equal-size-interval-50 --timeout 30
```

Reproduce the separate matrix:

```bash
docker compose run --rm scheduler python -m experiments.compare_schedulers \
  --workload prefill-decode-many --config-dir switch_8rank \
  --compute-policies fifo sjf ljf app-layer-criticality \
  --network-policies fifo sjf ljf app-layer-criticality --timeout 30 \
  -- --requests-num 7 --request-interval-us 250 --decode-tokens 4
```

## Preserved evidence

Compact results are copied outside the ignored raw-output tree in
[`docs/results/request-latency-20261206/`](results/request-latency-20261206/):

- [Full 36-row comparison](results/request-latency-20261206/latency_tradeoffs.md)
  and [CSV](results/request-latency-20261206/latency_tradeoffs.csv).
- [Original aggregate metrics](results/request-latency-20261206/results.json),
  [per-request metrics](results/request-latency-20261206/requests.csv), and
  [case/config manifest](results/request-latency-20261206/study.json).
- [Simulator revision, configuration hashes, and raw-summary/trace hashes](results/request-latency-20261206/provenance.json).
- [Analysis script](results/request-latency-20261206/compare_latency_metrics.py)
  that regenerates the comparison table, CSV, and chart from this archive.

With Python and Matplotlib installed, regenerate the archived comparison without
running any simulations:

```bash
python3 docs/results/request-latency-20261206/compare_latency_metrics.py
```

Or use the container's plotting dependencies:

```bash
docker compose run --rm \
  -v ./docs/results/request-latency-20261206:/study \
  scheduler python /study/compare_latency_metrics.py
```

For a fresh sweep, copy this analysis script into its new output directory and run
it there; it reads sibling `study.json` and `results.json` files.

The source run was
`scheduler/results/raw/20261206T200137.678783Z-request-latency-study/`.
Raw event/timing files remain local and are not included in the compact archive;
this archive can regenerate the report, not independently reconstruct callbacks.
The original experiment did not record its source commit or uncommitted diff, so
provenance does not infer either from the current checkout.

## Remaining work

No additional simulations are required to report the bounded scheduler findings
above. Correct TP4/GQA compute accounting and bandwidth-unit interpretation before
presenting Llama sensitivity curves as final quantitative results. Repair the
sweep helper before relying on unattended runs. More requests, varied arrival
models, and packet-level/hardware validation would be extensions, not evidence
already supplied by this study. See [NEXT_STEPS.md](NEXT_STEPS.md).
