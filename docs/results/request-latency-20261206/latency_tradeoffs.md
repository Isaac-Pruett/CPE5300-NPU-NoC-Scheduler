# Latency and makespan comparison

Existing 36-run sweep: 12 cases, seven requests per case, FIFO compute, shared-switch analytical backend.
Mean/worst latency are arrival-to-final-feedback times. Makespan is maximum rank completion time from simulation time zero.
All times below are simulated milliseconds. Lower is better. These are deterministic synthetic cases, not hardware measurements or statistical trials.

| Case | Network policy | Mean latency (ms) | Worst latency (ms) | Makespan (ms) | Mean change | Worst change | Makespan change |
|---|---|---:|---:|---:|---:|---:|---:|
| small-decode-interval-0 | fifo | 14.502 | 14.802 | 14.802 | +0.00% | +0.00% | +0.00% |
| small-decode-interval-0 | sjf | 13.000 | 13.838 | 13.838 | -10.36% | -6.51% | -6.51% |
| small-decode-interval-0 | app-layer-criticality | 13.000 | 13.838 | 13.838 | -10.36% | -6.51% | -6.51% |
| small-decode-interval-250 | fifo | 13.752 | 14.202 | 14.802 | +0.00% | +0.00% | +0.00% |
| small-decode-interval-250 | sjf | 12.250 | 12.576 | 13.838 | -10.93% | -11.45% | -6.51% |
| small-decode-interval-250 | app-layer-criticality | 12.250 | 12.576 | 13.838 | -10.93% | -11.45% | -6.51% |
| small-decode-interval-1000 | fifo | 10.964 | 13.222 | 14.422 | +0.00% | +0.00% | +0.00% |
| small-decode-interval-1000 | sjf | 10.000 | 11.526 | 13.838 | -8.80% | -12.82% | -4.05% |
| small-decode-interval-1000 | app-layer-criticality | 10.000 | 11.526 | 13.838 | -8.80% | -12.82% | -4.05% |
| large-decode-interval-250 | fifo | 33.964 | 36.964 | 38.464 | +0.00% | +0.00% | +0.00% |
| large-decode-interval-250 | sjf | 33.964 | 36.964 | 38.464 | +0.00% | +0.00% | +0.00% |
| large-decode-interval-250 | app-layer-criticality | 33.964 | 36.964 | 38.464 | +0.00% | +0.00% | +0.00% |
| large-decode-interval-1000 | fifo | 29.948 | 32.483 | 38.483 | +0.00% | +0.00% | +0.00% |
| large-decode-interval-1000 | sjf | 30.126 | 32.483 | 38.483 | +0.60% | +0.00% | +0.00% |
| large-decode-interval-1000 | app-layer-criticality | 26.686 | 34.916 | 40.916 | -10.89% | +7.49% | +6.32% |
| large-decode-interval-2000 | fifo | 24.691 | 27.983 | 39.435 | +0.00% | +0.00% | +0.00% |
| large-decode-interval-2000 | sjf | 25.555 | 28.733 | 39.233 | +3.50% | +2.68% | -0.51% |
| large-decode-interval-2000 | app-layer-criticality | 23.951 | 30.666 | 40.416 | -3.00% | +9.59% | +2.49% |
| fast-compute-large-decode-interval-250 | fifo | 31.630 | 34.809 | 36.309 | +0.00% | +0.00% | +0.00% |
| fast-compute-large-decode-interval-250 | sjf | 31.630 | 34.809 | 36.309 | +0.00% | +0.00% | +0.00% |
| fast-compute-large-decode-interval-250 | app-layer-criticality | 29.318 | 39.902 | 41.402 | -7.31% | +14.63% | +14.03% |
| fast-compute-large-decode-interval-500 | fifo | 29.466 | 33.323 | 36.323 | +0.00% | +0.00% | +0.00% |
| fast-compute-large-decode-interval-500 | sjf | 30.180 | 33.323 | 36.323 | +2.42% | +0.00% | +0.00% |
| fast-compute-large-decode-interval-500 | app-layer-criticality | 25.358 | 34.586 | 37.586 | -13.94% | +3.79% | +3.48% |
| fast-compute-large-decode-interval-1000 | fifo | 26.555 | 30.340 | 36.340 | +0.00% | +0.00% | +0.00% |
| fast-compute-large-decode-interval-1000 | sjf | 27.269 | 30.340 | 36.340 | +2.69% | +0.00% | +0.00% |
| fast-compute-large-decode-interval-1000 | app-layer-criticality | 22.449 | 30.348 | 36.348 | -15.46% | +0.02% | +0.02% |
| equal-size-interval-50 | fifo | 5.118 | 5.437 | 5.737 | +0.00% | +0.00% | +0.00% |
| equal-size-interval-50 | sjf | 5.118 | 5.437 | 5.737 | +0.00% | +0.00% | +0.00% |
| equal-size-interval-50 | app-layer-criticality | 3.894 | 6.240 | 6.540 | -23.93% | +14.77% | +14.00% |
| equal-size-interval-250 | fifo | 4.228 | 4.537 | 5.849 | +0.00% | +0.00% | +0.00% |
| equal-size-interval-250 | sjf | 4.228 | 4.537 | 5.849 | +0.00% | +0.00% | +0.00% |
| equal-size-interval-250 | app-layer-criticality | 3.383 | 4.996 | 6.496 | -19.99% | +10.12% | +11.06% |
| equal-size-interval-500 | fifo | 3.187 | 3.675 | 6.134 | +0.00% | +0.00% | +0.00% |
| equal-size-interval-500 | sjf | 3.187 | 3.675 | 6.134 | +0.00% | +0.00% | +0.00% |
| equal-size-interval-500 | app-layer-criticality | 2.858 | 3.490 | 6.490 | -10.31% | -5.01% | +5.81% |

## Case counts versus FIFO

Negative changes are improvements; zero denotes a tie (within 1e-6 percentage points).

### sjf
- Mean request latency: 3 improved, 5 tied, 4 worsened; change range -10.93% to +3.50%.
- Worst request latency: 3 improved, 8 tied, 1 worsened; change range -12.82% to +2.68%.
- Makespan: 4 improved, 8 tied, 0 worsened; change range -6.51% to +0.00%.

### app-layer-criticality
- Mean request latency: 11 improved, 1 tied, 0 worsened; change range -23.93% to +0.00%.
- Worst request latency: 4 improved, 1 tied, 7 worsened; change range -12.82% to +14.77%.
- Makespan: 3 improved, 1 tied, 8 worsened; change range -6.51% to +14.03%.

