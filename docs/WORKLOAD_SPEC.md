# Fixed workload specification: laptop-scale simulation

Accepted study size, November 29, 2026. This describes a planned synthetic
workload, not a model currently executed by the runner. The student implements
it using [the implementation plan](NEXT_STEPS.md).

## Study case

| Parameter | Fixed value |
| --- | --- |
| Architecture basis | Llama-3.3-70B-based dense Transformer; synthetic execution trace |
| Simulated accelerators | 8 |
| Prefill | Ranks 0–3: one tensor-parallel worker, TP=4 |
| Decode | Ranks 4–7: one tensor-parallel worker, TP=4 |
| Layers | 80 |
| Hidden dimension | 8192 |
| Attention / KV heads | 64 / 8 |
| Head dimension | 128 |
| Batch size | 4 sequences, one batch |
| Prompt length | 1024 tokens per sequence |
| Output length | 16 total tokens per sequence |
| Output convention | First token produced from prefill, followed by 15 incremental decode passes |
| KV elements | BF16, 2 bytes per element |
| Collective activations | BF16, 2 bytes per element |
| Weight precision | Reference metadata only initially; not used to derive compute times |
| Compute durations | Explicit synthetic inputs; select/document them once, then hold fixed |
| KV handoff | Bulk after prefill, identical shard layout, 0→4 / 1→5 / 2→6 / 3→7 |
| Batch overlap | None in the first experiment |
| Backend | Existing congestion-aware analytical backend |
| Independent variables | Network bandwidth/latency first; topology separately |

The architectural dimensions above define this synthetic trace. Verify them
against a pinned upstream model configuration before claiming exact model fidelity.
The model card is [Meta's Llama 3.3 70B](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct).
No weights, tokenizer, model download, or inference engine is required to generate
these traces. The simulation does not evaluate output quality or quantization.

Compute duration values, per-layer compute segmentation, collective placement and
algorithm still need a documented implementation decision. A model name does not
supply those timings. Do not claim the workload is fully specified until those
choices are recorded and frozen. Do not scale durations for different vendors.

## Prompt KV handoff accounting

For uncompressed, non-replicated logical prompt KV state:

```text
bytes = batch × prompt_tokens × layers × 2(K,V) × KV_heads × head_dim × element_bytes
      = 4 × 1024 × 80 × 2 × 8 × 128 × 2
      = 1,342,177,280 bytes = 1.25 GiB
```

Four equal shards give 335,544,320 bytes (320 MiB) per matching rank pair.
Each rank owns two of the eight KV heads in the assumed layout. Four SENDs sum
to the logical total; matching RECV records do not double the transmitted volume.
Padding, metadata, replication and protocol overhead are excluded unless modeled
explicitly. Later decode steps extend KV state locally; do not resend the full
prompt cache each step. State precisely which generated tokens have cached KV
when adding memory accounting later.

Collective activation precision is separate from KV precision. Derive collective
payloads from the chosen computation/sharding scheme, and distinguish logical
collective input bytes from all bytes sent by the communication algorithm.

## Why this is suitable for a laptop

The eight chips are simulated endpoints. Message sizes are metadata: a modeled
1.25 GiB handoff does not require allocating a corresponding byte buffer or
loading a 70B model. Host cost comes from event graphs, dependency validation,
backend queues, telemetry, and plotting.

Reducing output length limits repeated layer work and communication events.
Batch/prompt sizes reduce modeled transfer sizes; they need not reduce event
count if the trace represents a batch with aggregate operations. Explicit
point-to-point collective decomposition can create many more events than native
collective nodes. There is no guaranteed runtime or peak-RAM bound yet.

Run the tiny case first. Then measure one full study run's wall time, event count,
and host memory use before launching a sweep. If necessary, decide on a smaller
study size before collecting comparative results, document the change, and rerun
all networks with that same size. Do not shrink only the slowest network's workload.
For rendering, use the existing Gantt time-window/event limits; truncation affects
the display rather than the saved CSV.

## Development case, not a reported experiment

Keep eight ranks and TP4 groups, but use one layer, one sequence, 16 prompt tokens,
and two total output tokens (one prefill token plus one decode pass). Keep eight
KV heads, head dimension 128 and two-byte KV elements.

```text
1 × 16 × 1 × 2 × 8 × 128 × 2 = 65,536 bytes total
65,536 / 4 = 16,384 bytes per shard
```

Use small explicit compute durations that are easy to check by hand. This case
exists to validate byte accounting, dependencies, group communication and timing.
Its results must not be mixed with the study case.

## Claims this experiment can support

Compare KV handoff time, defined phase/step durations, and overall completion
under a fixed trace and changed networks. One batch with a bulk handoff before
decode does not demonstrate interference between incoming prefill KV traffic and
another batch's active decode. Sixteen output tokens do not establish a real
serving-system tail-latency distribution. Hardware calibration and phase-aware
routing remain separate extensions.
