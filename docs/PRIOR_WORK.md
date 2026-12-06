# Prior work and justification for the phase-aware policy

This document records the literature that supports the project's design choices so
the final paper can cite them. Each entry notes what the source establishes and
how it maps to a decision in this project. Summaries are paraphrased for licensing
compliance; verify each quotation and the exact venue/year against the linked
source before citing.

> Caution: arXiv identifiers below were returned by search and should be
> re-verified (title, authors, year, venue) before they go in a bibliography.
> Treat them as leads, not final citations.

## What the design decisions are

1. The workload is disaggregated prefill/decode LLM inference on eight simulated
   accelerators (4 prefill, 4 decode) with a bulk KV-cache handoff.
2. The compute model is a first-order roofline bound; prefill is compute-bound and
   decode is memory-bound.
3. The contribution is a **phase-aware communication policy** that prioritizes
   latency-sensitive decode traffic over bulk prefill/KV traffic, with
   priority-aware aging so bulk traffic cannot starve.
4. The policy is realized as **offline policy-ordered injection** (Option C): the
   policy decides the order/priority in which transfers are released, and ASTRA-sim
   provides the timing on a fixed fabric. In-network (router-arbiter) enforcement
   is described as the hardware extension carried out by the embedded partner.

## 1. Prefill/decode disaggregation exists to stop phase interference

Disaggregated serving separates prefill and decode onto distinct pools precisely
because the two phases have different resource demands and interfere when mixed.

- "Should You Split Decode? Disaggregation Across Future Models and Accelerators"
  — prefill/decode disaggregation is deployed in production to isolate phases with
  different resource demands.
  <https://arxiv.org/pdf/2611.08299.pdf>
- "Energy-Efficient Disaggregated LLM Serving via Phase-Aware Placement and DVFS"
  — prefill/decode disaggregation is increasingly adopted to improve the
  latency–throughput tradeoff and meet TTFT and TPOT SLOs.
  <https://arxiv.org/html/2602.18755v2>

Supports: the 4-prefill / 4-decode split and the premise that phases should be
treated differently.

## 2. Prefill and decode contend, and that contention is a scheduling problem

- "Large-Scale LLM Inference with Heterogeneous Workloads: Prefill-Decode
  Contention and Asymptotically Optimal Control" — frames inference as a
  compute-intensive prefill phase followed by a memory-bound decode phase, with
  contention between them as the key operational challenge.
  <https://arxiv.org/pdf/2602.02987.pdf>
- "Breaking the Prefill-Decode Seesaw for Memory-Bound MoE Inference" — prefill is
  compute-bound and benefits from aggressive loading; decode is I/O-bound and needs
  conservative transfers.
  <https://arxiv.org/html/2610.39216>

Supports: the roofline result in [COMPUTE_MODEL.md](COMPUTE_MODEL.md) (prefill
compute-bound, decode memory-bound) and the motivation for treating the two phases
with different scheduling priority.

## 3. KV-cache transfer time is on the critical latency path

- "NetKV: Network-Aware Decode Instance Selection for Disaggregated LLM Inference"
  — the KV cache must traverse the network before decoding begins, so transfer time
  enters the Time-To-First-Token budget directly; current schedulers ignore
  topological distance and dynamic congestion.
  <https://arxiv.org/html/2606.03910>
- "A Disaggregated Inference Framework with Low-Latency KV Cache Transfer and
  Load-Aware Scheduling" (FlowKV) — reduces average KV-cache transfer latency
  substantially by optimizing the transfer, nearly eliminating its share of total
  request latency.
  <https://arxiv.org/html/2504.03775v1>

Supports: modeling the 1.25 GiB KV handoff as a first-class, latency-relevant
network event, and reporting KV-handoff time as a metric.

## 4. Priority and aging are established scheduling mechanisms here

- "Multi-Layer Scheduling for MoE-Based LLM Reasoning" — explores shortest-job-first
  and **priority-aware aging** at the request level, plus load-aware dispatching.
  <https://arxiv.org/html/2602.21626v2>
- "1Introduction" (KV-cache SLO work) — high request rates cause severe
  **head-of-line (HOL) blocking** in existing inference systems.
  <https://arxiv.org/html/2601.20309>

Supports: the exact fairness mechanism used here (decode priority with aging so
bulk traffic is promoted after waiting), and the HOL-blocking problem the policy
is meant to relieve.

## 5. Why Option C (policy-ordered injection), not a router patch

The surveyed systems schedule at the request, instance, or transfer level and run
on a fixed transport, rather than modifying a network router's internal arbiter:

- NetKV selects which decode instance receives a cache.
  <https://arxiv.org/html/2606.03910>
- FlowKV optimizes the transfer itself.
  <https://arxiv.org/html/2504.03775v1>
- "Topology-Aware Data Movement for Disaggregated GPU Inference" selects transport
  per transfer and pipelines layer-by-layer transfers to hide latency behind
  compute; it explicitly notes full hardware evaluation is beyond academic
  resources and uses analytical models and projections instead.
  <https://arxiv.org/pdf/2607.28633v2>

Two justifications follow:

1. **Method precedent.** Deciding transfer order/priority and measuring it on a
   fixed fabric is the common, well-supported approach. This project does the same:
   the policy orders transfer injection; ASTRA-sim provides timing.
2. **Analytical-modeling precedent.** The topology-aware work above explicitly
   justifies using analytical models and projections because full heterogeneous
   hardware is not available to academics. That is the same justification for using
   ASTRA-sim's analytical backend here instead of a physical cluster.

In-network arbiter enforcement (choosing the highest-priority ready message inside
the router) is the natural hardware realization and is assigned to the embedded
partner. Presenting the policy in simulation and in a hardware arbiter together
spans both levels.

## 6. Honest limitations to state in the paper

- Results are from an analytical simulator, not measured hardware.
- Compute durations are roofline-estimated, not profiled.
- The policy is enforced by injection ordering in simulation; true per-cycle router
  arbitration is the hardware extension, not the simulation result.
- Vendor network configurations, if included, are specification-derived bandwidth
  scenarios, not calibrated cluster models.

## Citation checklist before submission

- [ ] Re-verify every title, author list, venue, and year from the source page.
- [ ] Replace arXiv-id leads with published venue citations where they exist.
- [ ] Confirm each paraphrase matches the source's actual claim.
- [ ] Keep any direct quotation under the source's reproduction limit and attribute
      it inline.
