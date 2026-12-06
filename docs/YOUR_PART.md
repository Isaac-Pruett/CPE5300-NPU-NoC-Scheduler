# What you build vs. what is already done

This guide separates the infrastructure (done, AI-assisted, safe to use as-is) from
the parts you own and should program, understand, and write about yourself. It is
written so you can pick up the project, finish it, write the report, and pivot the
smart-network idea into future work.

Course AI policy assumed here: **support/infrastructure may be AI-assisted; the
research design, analysis, and writing must be yours.**

## Already built (infrastructure — use, do not rebuild)

| Piece | File | What it does |
| --- | --- | --- |
| Event model | `scheduler/speculative/event_model.py` | The COMPUTE/SEND/RECV vocabulary and validation rules |
| Workload generator | `scheduler/workloads/disaggregated_prefill_decode.py` | Builds the 8-rank prefill/KV/decode event graph |
| Roofline model | `scheduler/workloads/roofline.py` | Turns Llama dimensions into per-layer compute times |
| Trace converter | `scheduler/tracegen/spec_to_chakra.py` | Event graph to Chakra `.et` (mechanical format glue) |
| Runner | `scheduler/astra/run.py` | Build trace, convert, launch ASTRA, save results |
| Config loader | `scheduler/astra/configuration.py` | Loads/validates `network.yml`, `system.json` |
| Plotting | `scheduler/experiments/plot_option_d.py` | Builds the four figures from saved runs |
| Simulator | ASTRA-sim + patches (in the Docker image) | Replays the traces on a modeled network |

These produce verified results (see [RESULTS.md](RESULTS.md),
[INFERENCE_STUDY.md](INFERENCE_STUDY.md)). You do not need to rewrite any of them.

## Your part (program, understand, and write yourself)

### 1. Understand the core (so you can defend it)
Read, in order, until you can explain each without notes:
- [COMPUTE_MODEL.md](COMPUTE_MODEL.md) + `roofline.py` — why prefill is compute-bound
  and decode is memory-bound.
- `event_model.py` lines 11-80 — the three operations and the matching/dependency
  rules.
- `disaggregated_prefill_decode.py` — the `append` helper (per-rank auto-chaining),
  `append_tp_ring` (the 6-step ring and the previous/completed snapshot), and the
  three phase loops.

You should be able to answer: why does a ring all-reduce over 4 ranks take 6 steps?
why does the KV handoff sit on the critical path? why does decode time scale as
1/HBM?

### 2. Own the experiment design
For each of the four sweeps (bandwidth, latency, topology, HBM), be able to state
in your own words: what is varied, what is held fixed, and why that isolates the
effect. These choices are the research content and must be yours.

### 3. Rewrite the analysis in your own words
The hypotheses and interpretations in [INFERENCE_STUDY.md](INFERENCE_STUDY.md) and
[RESULTS.md](RESULTS.md) are AI-drafted. Replace them with your own predictions and
conclusions. The factual tables and the verification section can stay; the prose
around them should be yours.

### 4. Verify the inputs you cite
Re-check the vendor bandwidth numbers against primary vendor sources before putting
them in the report. Note which are specification-derived and which (Jalapeno) are
synthetic placeholders.

### 5. Write the report
Lead with one umbrella question (for example: "for a fixed disaggregated Llama-70B
workload, how is end-to-end time split between compute and communication, and which
resources move the needle?"), then present the four sweeps as sub-answers, then the
verification, then limitations. Use the four figures in `scheduler/results/`.

## Optional: extend the study (if you want more scope)

Each is a plug-in on the existing flow, no new tooling:
- **2-D hierarchical topology**: `network.yml` accepts lists, e.g.
  `topology: [FullyConnected, Switch]`, `npus_count: [4, 2]`, with fast intra-group
  and slow inter-group bandwidth. Tests how the KV handoff (which crosses groups)
  responds to the intra/inter ratio.
- **Model-size axis**: run the generator with 7B / 70B / 405B dimensions to show how
  the compute/communication balance shifts with scale.
- **Collective algorithm**: change `all-reduce-implementation` in `system.json`
  (verify which algorithm names your pinned ASTRA accepts first).

## Pivoting the smart-network idea into the report

Phase-aware scheduling (prioritize decode traffic over bulk KV traffic) was
explored and shelved; see the future-work note in [RESULTS.md](RESULTS.md) and
[NEXT_STEPS.md](NEXT_STEPS.md). To present it honestly:

- State it as a **motivated hypothesis and an attempted extension**, not a result.
- Explain *why* it was hard: the analytical backend does not model link-level packet
  queuing, so the policy has nothing to arbitrate; demonstrating it needs the
  packet-level ns-3 backend, where the measured effect was small and load-dependent.
- Position it as the natural next step a follow-on project would pursue.

This turns a dead end into a credible "future work" section: you identified a real
problem, attempted it, found the modeling requirement, and scoped it correctly.

## Done-to-spec checklist (your part)

- [ ] You can explain the roofline model and the three-operation event vocabulary.
- [ ] You can justify each sweep's design (what varies, what is fixed, why).
- [ ] The hypotheses and interpretation sections are rewritten in your words.
- [ ] Vendor numbers re-verified against primary sources.
- [ ] The report leads with a clear question and presents the four verified results.
- [ ] The smart-network idea is framed as attempted future work with its honest
      modeling caveat.
