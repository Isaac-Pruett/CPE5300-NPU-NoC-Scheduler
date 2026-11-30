# Hardware targets and configuration cleanup

## Study boundary

The target comparison is a fixed eight-chip workload: one TP4 prefill worker and
one TP4 decode worker. Target network families are NVIDIA Rubin/NVLink 6,
AMD MI455X scale-up, Google TPU7x/Ironwood ICI, and OpenAI/Broadcom Jalapeño.
No accurate eight-chip vendor model is implemented by this documentation update.

A network-only experiment holds compute durations and memory assumptions fixed.
A full chip-performance comparison would change those quantities and therefore
answer a different question. Keep chip reference specifications separate from
active network parameters. Roofline is currently required to be disabled; HBM
capacity is descriptive, not an enforced allocator limit. Advertised FLOPS or
HBM bandwidth in a JSON file do not calibrate the current simulation.

The fixed batch/sequence sizes and precision are in
[WORKLOAD_SPEC.md](WORKLOAD_SPEC.md). Every platform receives the same traces;
synthetic compute durations stay fixed regardless of advertised chip throughput.

## Cleanup performed

Complete existing presets remain in [configs](../scheduler/astra/configs/) because
tests, demo commands and benchmark defaults use them. `two_rank` is the regression
baseline; `h100_sxm_pair`, `tpu_v3_pair`, `ethernet_100g_pair`, and
`jetson_orin_nano` are supporting/legacy experiments. `jalapeno_experimental` is
still an uncalibrated two-rank placeholder, not the proposed new eight-chip target.

Unused, incomplete drafts were moved intact to
[config_drafts](../scheduler/astra/config_drafts/): `NVIDIA_H100`, `TPU_v3`, and
`workloads`. Their alternate JSON schema, roofline settings and training-oriented
example do not implement runnable presets for this runner. They are reference
material only. Nothing was deleted from those drafts or promoted to valid hardware.

## Evidence to collect for the new targets

Sources checked November 29, 2026. Record the exact source version, date, units,
directionality, operating mode, and mapping assumptions in each proposed profile.
Do not copy the AI conversation's unsourced numbers into runnable configurations.

| Target | Verified reference / unresolved modeling requirement |
| --- | --- |
| Rubin | Current product table lists 288 GB HBM4, 19.2 TB/s HBM and 3 TB/s NVLink; 50 PFLOPS NVFP4 inference is sparse. Derive port/link allocation and switch assumptions rather than assigning aggregate bandwidth to every pair. [NVIDIA](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) |
| MI455X | AMD lists 432 GB HBM4, 23.3 TB/s memory bandwidth, and 3.6 TB/s bidirectional scale-up UALoE. An eight-chip fabric still needs specified switches, per-port rates, latency and oversubscription. [AMD](https://www.amd.com/en/products/accelerators/instinct/mi400/mi455x.html) |
| TPU7x / Ironwood | Eight-chip slice is 2×2×2; six ICI links per chip have 200 GB/s bidirectional bandwidth each in the documented architecture. Small slices are mesh-connected; torus descriptions apply to larger slices. Boundary links and routing must match the actual chosen slice. [Google](https://docs.cloud.google.com/tpu/docs/tpu7x) |
| Jalapeño | The official announcement and first-results article identify architecture and benchmark context, but do not by themselves establish the pasted 600/200 GB/s network parameters. Find a primary technical specification and derive the topology; otherwise label a synthetic sensitivity scenario or omit it from calibrated comparisons. [Announcement](https://openai.com/index/openai-broadcom-jalapeno-inference-chip/), [first results](https://openai.com/index/jalapeno-first-results/) |

Older NVIDIA architecture articles may show different bandwidth figures. Record
which revision is modeled; do not mix figures from different source revisions.
A vendor's whole-rack headline is not a per-link rate for an eight-chip subset.

## What a future runnable preset must contain

Use complete directories with `network.yml`, `system.json`, `remote_memory.json`,
and `profile.json`. Names such as `rubin_8_network`, `mi455x_8_network`,
`ironwood_8_network`, and `jalapeno_8_network` are proposed, not existing CLI presets.
Keep the current flat discovery layout unless you deliberately update discovery,
resolver behavior, docs and tests together.

Each profile should record:

- Rank meaning, eight-chip role mapping, worker groups and physical placement.
- Model status: synthetic, specification-derived, or measurement-validated.
- Every source value separately from its converted active parameter.
- Per-link versus aggregate and unidirectional versus bidirectional bandwidth.
- Switch ports, injection limits, hop latency, routing and oversubscription assumptions.
- Unknown fields and sensitivity ranges; no unexplained guessed constants.
- Fixed compute/system/memory settings and any required topology dimension changes.

The generic loader accepts FullyConnected/Ring/Switch names, not Mesh2D/3D or an
arbitrary graph. A dimensional shape accepted by the parser is not proof that
its connectivity or routing reproduces Ironwood. Inspect the pinned backend and
validate connectivity/hops before adding a new topology or updating the allowlist.
Likewise, a FullyConnected graph is not automatically equivalent to a shared
switch with finite injection and fabric capacity.

## Accuracy gates you must implement or demonstrate

1. Hand-check one transfer's serialization and latency with recorded units.
2. Validate per-endpoint injection limits and simultaneous-transfer contention.
3. Check the intended graph, degree, shortest-path/hop behavior, and boundaries.
4. Verify within-pool collectives and cross-pool KV shards conserve bytes.
5. Freeze identical traces across network runs and verify their hashes.
6. Compare with a primary published measurement or appropriate microbenchmark
   before describing the model as calibrated; explain differences and uncertainty.

If there is insufficient evidence, report a hardware-inspired network sensitivity
study. Full accurate device modeling would additionally require a compute/memory
model, model-fit checks, runtime/kernel effects, and calibration outside the scope
of this fixed-workload network experiment.
