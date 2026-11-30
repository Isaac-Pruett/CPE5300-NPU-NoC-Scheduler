
"""
This fille generates an 8 rank inference pipeline split
evenly between prefill and decode. This will be the primary configuration
for the experiments
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from speculative.event_model import Event, EventTrace, EventType


# compute_roofline_layer_us

# load_chip_profile



def build_disaggregated_4p4d(
    num_layers: int = 80,
    batch_size: int = 32,
    prompt_len: int = 4096,
    decode_tokens: int = 256,
    hidden_size: int = 8192,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    total_params_b: float = 70.0,
    peak_tflops_fp8: float = 6700.0,
    hbm_bw_gbps: float = 15400.0,
    mfu: float = 0.65,
    hbm_eff: float = 0.75,
    prefill_layer_compute_us: int | None = None,
    decode_layer_compute_us: int | None = None,
    pipelined_kv: bool = False,
    concurrent_requests: int = 1,
    request_interarrival_us: int | None = None,
    profile: dict[str, Any] | None = None,

) -> EventTrace:
    if min(num_layers, batch_size, prompt_len, decode_tokens, concurrent_requests) < 1:
        raise ValueError("num_layers, batch_size, prompt_len, decode_tokens, and concurrent_requests must be positive")

    profile_data = dict(profile or {})
    #eff_tflops = float(profile_data.get("peak"))

    prefill_tp_bytes = batch_size * prompt_len * hidden_size * 2
    decode_tp_bytes = batch_size * 1 * hidden_size * 2
    kv_bytes_per_rank = (batch_size * prompt_len * 327_680) // 4

    prefill_ranks = [0, 1, 2, 3]
    decode_ranks = [4, 5, 6, 7]
    events: list[Event] = []
    last: dict[int, int] = {}

    def append(kind: EventType, rank: int, name: str, phase: str, **fields: Any) -> None:
        ev = Event(
            event_id=len(events), event_type=kind, rank=rank, name=name,
            phase=phase, dependencies=[last[rank]] if rank in last else [], **fields,
        )
        events.append(ev)
        last[rank] = ev.event_id

    def append_tp_ring(ranks: list[int], label: str, phase: str, total_bytes: int) -> None:
        chunk = total_bytes // 4
        for step in range(6):  # 2 * (4 - 1) ring steps
            for i, src in enumerate(ranks):
                dst = ranks[(i + 1) % 4]
                tag = f"{label}_ring{step}_{src}_{dst}"
                append(EventType.SEND, src, f"{tag}_s", phase, src=src, dst=dst, bytes=chunk, tag=tag)
                append(EventType.RECV, dst, f"{tag}_r", phase, src=src, dst=dst, bytes=chunk, tag=tag)

    # 1. Prefill (Ranks 0..3)
    for layer in range(num_layers):
        for r in prefill_ranks:
            append(EventType.COMPUTE, r, f"prefill_L{layer}", "prefill", duration_us=p_us)
        append_tp_ring(prefill_ranks, f"prefill_L{layer}_attn", "prefill", prefill_tp_bytes)
        append_tp_ring(prefill_ranks, f"prefill_L{layer}_mlp", "prefill", prefill_tp_bytes)

    # 2. KV-Cache Handoff (0->4, 1->5, 2->6, 3->7)
    for p_rank, d_rank in zip(prefill_ranks, decode_ranks):
        tag = f"kv_xfer_{p_rank}_{d_rank}"
        append(EventType.SEND, p_rank, f"{tag}_s", "prefill", src=p_rank, dst=d_rank, bytes=kv_bytes_per_rank, tag=tag)
        append(EventType.RECV, d_rank, f"{tag}_r", "prefill", src=p_rank, dst=d_rank, bytes=kv_bytes_per_rank, tag=tag)

    # 3. Decode (Ranks 4..7)
    for step in range(1, decode_tokens + 1):
        for layer in range(num_layers):
            for r in decode_ranks:
                append(EventType.COMPUTE, r, f"dec{step}_L{layer}", "decode", duration_us=d_us)
            append_tp_ring(decode_ranks, f"dec{step}_L{layer}_attn", "decode", decode_tp_bytes)
            append_tp_ring(decode_ranks, f"dec{step}_L{layer}_mlp", "decode", decode_tp_bytes)
        for dst in decode_ranks[1:]:
            tag = f"dec{step}_tok_4_{dst}"
            append(EventType.SEND, 4, f"{tag}_s", "decode", src=4, dst=dst, bytes=batch_size * 4, tag=tag)
            append(EventType.RECV, dst, f"{tag}_r", "decode", src=4, dst=dst, bytes=batch_size * 4, tag=tag)

    trace = EventTrace(
        num_ranks=8,
        events=events,
        parameters={
            "workload": "disaggregated_4p4d_llama70b",
            "decode_tokens": decode_tokens,
            "peak_tflops_fp8": tflops,
            "hbm_bw_gbps": hbm_bw,
            "prefill_layer_compute_us": p_us,
            "decode_layer_compute_us": d_us,
            "profile": cfg,
        },
    )
    trace.validate()
    return trace



if __name__ == "__main__":
    main()
