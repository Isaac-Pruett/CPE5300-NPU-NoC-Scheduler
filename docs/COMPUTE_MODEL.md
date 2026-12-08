# Compute model: roofline estimation of per-layer time

> **Review status — historical model description, not validated TP4/GQA timing.**
> The analysis below is preserved for review. Archived Llama runs charge full-layer
> compute to each TP4 rank; projection FLOPs remain MHA-like despite GQA-aware
> parameter bytes. The GQA and comparison-validity claims below are therefore not
> established: shared modeling errors can change policy behavior as well as
> absolute time. TP/GQA corrections have not been implemented. SI/binary bandwidth
> conventions and absolute KV completion vs handoff duration also need resolution;
> sweep helpers retain prompt-forwarding, output-naming, and partial-run checking
> defects. Treat archived curves as exploratory. See [NEXT_STEPS.md](NEXT_STEPS.md)
> and the separate [verified scheduler results](SCHEDULER_RESULTS.md).

This project estimates per-layer compute time with a first-order **roofline**
model instead of hand-typed durations. This makes it a natural ASTRA-sim study:
compute time is derived from hardware and model parameters, and every number is
auditable. The implementation is
[`scheduler/workloads/roofline.py`](../scheduler/workloads/roofline.py).

## The model

For each layer and phase:

```text
t_compute = flops_per_layer      / (peak_flops  * mfu)
t_memory  = bytes_moved_per_layer / (hbm_bytes_s * hbm_eff)
t_layer   = max(t_compute, t_memory)
```

- `peak_flops`: vendor peak compute at the serving precision, in FLOP/s.
- `hbm_bytes_s`: vendor peak HBM bandwidth, in bytes/s.
- `mfu`: achieved fraction of peak FLOPs (model FLOPs utilization).
- `hbm_eff`: achieved fraction of peak HBM bandwidth.

The layer is bounded by whichever term is larger. This is the defining roofline
assumption.

## Why roofline and not SCALE-Sim

SCALE-Sim gives cycle-level systolic-array timing and is more accurate, but it is
a separate tool with its own configuration and output format, and integrating it
is a project in itself. The roofline bound is the standard first-order estimate in
distributed-ML co-design, it is 15 lines of auditable arithmetic, and it already
exposes the key result (the prefill/decode asymmetry). SCALE-Sim is documented
future work.

## The key result the model produces

With a representative accelerator (~1000 TFLOP/s BF16, ~3.35 TB/s HBM, mfu 0.5,
hbm_eff 0.75) and the fixed Llama-3.3-70B layer shape:

| Phase   | Bound   | Compute term | Memory term |
| ------- | ------- | -----------: | ----------: |
| Prefill | compute |   ~16,200 us |     ~715 us |
| Decode  | memory  |       ~16 us |     ~688 us |

Prefill is compute-bound because it processes all 1024 prompt tokens. Decode is
memory-bound because it processes one token per step but still re-reads the layer
weights and the whole KV cache. This asymmetry is a known property of
autoregressive inference and is exactly why decode is latency-sensitive: its work
is cheap, so network stalls dominate its time. That motivates the phase-aware
network policy.

## Every assumption, with its justification

| Assumption                                   | Justification                                                                                                                       |
| -------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| Roofline `max(compute, memory)`              | Standard first-order bound; assumes full pipelining to the dominant resource; upper-bounds achievable throughput.                   |
| Forward-only FLOPs                           | Inference has no backward pass.                                                                                                     |
| 2 FLOPs per multiply-add                     | Standard Transformer FLOP accounting.                                                                                               |
| GQA projection sizes                         | Matches Llama grouped-query attention (Q over all heads; K, V over KV heads).                                                       |
| SwiGLU MLP (gate, up, down)                  | Matches Llama MLP structure.                                                                                                        |
| `mfu < 1` (default 0.5)                      | Real kernels never reach peak FLOPs; standard efficiency knob.                                                                      |
| `hbm_eff < 1` (default 0.75)                 | Memory controllers never reach peak bandwidth.                                                                                      |
| Weights counted as bytes moved, not executed | Simulator treats tensors as metadata; enables laptop-scale runs.                                                                    |
| Decode re-reads full KV cache                | Dominant decode memory cost; defines the memory bound.                                                                              |
| 1 us floor on any positive layer             | Trace stores integer per-event budgets; avoids zero-duration real work.                                                             |
| Attention/MLP split within a layer           | Workload generator splits the layer budget; both policies see the same split, so it cannot bias the FIFO-vs-phase-aware comparison. |

The strongest justification for the policy study specifically: **every
simplification is applied identically to both the FIFO and phase-aware runs**, so
it cannot manufacture a difference between them. The compute model affects the
absolute times, not the comparison.

## How this separates the two studies

- **Policy study (headline):** freeze one `ChipProfile`, vary only FIFO vs
  phase-aware. Compute durations are identical across both runs.
- **Platform study (breadth):** vary the `ChipProfile` per accelerator (different
  `peak_flops` and `hbm_bytes_s`), keep the policy fixed. Here "modeling platforms"
  is meaningful: each platform's FLOPs and HBM bandwidth change the roofline
  durations. Label these specification-derived, not measured.

Change compute, or network, or policy. Never two at once in one comparison.

## Honest labeling

Durations are **roofline-estimated**, not measured. State this in the report. The
model predicts first-order timing from published specs; it does not reproduce
kernel-level behavior, cache effects, or real serving tail latency.
