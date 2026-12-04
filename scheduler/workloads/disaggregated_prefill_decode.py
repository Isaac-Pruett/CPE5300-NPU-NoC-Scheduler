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
from workloads.roofline import ChipProfile, decode_layer_cost, prefill_layer_cost


def load_chip_profile(path: str | Path) -> ChipProfile:
    """Load a roofline ChipProfile from a JSON file.

    Required keys: name, peak_flops_per_s, hbm_bytes_per_s.
    Optional keys: mfu (default 0.5), hbm_eff (default 0.75).
    Convert vendor TFLOP/s and TB/s to FLOP/s and bytes/s before saving the file,
    and record the source and units alongside the values.
    """
    data = json.loads(Path(path).read_text())
    try:
        return ChipProfile(
            name=str(data["name"]),
            peak_flops_per_s=float(data["peak_flops_per_s"]),
            hbm_bytes_per_s=float(data["hbm_bytes_per_s"]),
            mfu=float(data.get("mfu", 0.5)),
            hbm_eff=float(data.get("hbm_eff", 0.75)),
        )
    except KeyError as exc:
        raise ValueError(f"chip profile missing required key: {exc}") from exc


def compute_roofline_layer_us(
    profile: ChipProfile,
    *,
    batch_size: int,
    prompt_len: int,
    decode_passes: int,
    hidden_size: int,
    ffn_hidden_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    weight_bytes: int = 2,
    kv_bytes: int = 2,
) -> tuple[int, int, dict[str, Any]]:
    """Return (prefill_us, decode_us, roofline_metadata) from the roofline model.

    The decode context length is the prompt plus the last decode step, which is
    the largest KV cache the decode phase re-reads in this fixed workload.
    """
    shape = dict(
        hidden_size=hidden_size,
        ffn_hidden_size=ffn_hidden_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        weight_bytes=weight_bytes,
        kv_bytes=kv_bytes,
    )
    prefill = prefill_layer_cost(
        profile, batch_size=batch_size, prompt_len=prompt_len, **shape
    )
    context_len = prompt_len + decode_passes
    decode = decode_layer_cost(
        profile, batch_size=batch_size, context_len=context_len, **shape
    )
    metadata = {
        "chip_name": profile.name,
        "peak_flops_per_s": profile.peak_flops_per_s,
        "hbm_bytes_per_s": profile.hbm_bytes_per_s,
        "mfu": profile.mfu,
        "hbm_eff": profile.hbm_eff,
        "ffn_hidden_size": ffn_hidden_size,
        "num_heads": num_heads,
        "decode_context_len": context_len,
        "prefill_bound": prefill.bound,
        "prefill_t_compute_us": prefill.t_compute_us,
        "prefill_t_memory_us": prefill.t_memory_us,
        "decode_bound": decode.bound,
        "decode_t_compute_us": decode.t_compute_us,
        "decode_t_memory_us": decode.t_memory_us,
    }
    return prefill.duration_us, decode.duration_us, metadata


def build_disaggregated_4p4d(
    num_layers: int = 80,
    batch_size: int = 4,
    prompt_len: int = 1024,
    decode_passes: int = 15,
    hidden_size: int = 8192,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    num_heads: int = 64,
    ffn_hidden_size: int = 28672,
    prefill_layer_compute_us: int | None = None,
    decode_layer_compute_us: int | None = None,
    chip_profile: ChipProfile | None = None,
    pipelined_kv: bool = False,
    concurrent_requests: int = 1,
    request_interarrival_us: int | None = None,
) -> EventTrace:
    """Split each layer budget equally between attention and MLP.

    Per-layer compute durations come from either explicit integer microseconds
    (prefill_layer_compute_us / decode_layer_compute_us) or a roofline estimate
    derived from chip_profile. Exactly one source must be supplied. Durations are
    integer microseconds: attention gets floor(total / 2), MLP gets the remainder.
    This split is a fixed modeling assumption, not a measured kernel breakdown.
    Prefill produces the first token before decode passes.
    """
    if min(num_layers, batch_size, prompt_len, decode_passes, concurrent_requests) < 1:
        raise ValueError(
            "num_layers, batch_size, prompt_len, decode_passes, and concurrent_requests must all be positive"
        )

    explicit = (
        prefill_layer_compute_us is not None or decode_layer_compute_us is not None
    )
    if explicit and chip_profile is not None:
        raise ValueError(
            "Supply either explicit layer compute durations or a chip_profile, not both"
        )

    roofline_metadata: dict[str, Any] | None = None
    if chip_profile is not None:
        prefill_layer_compute_us, decode_layer_compute_us, roofline_metadata = (
            compute_roofline_layer_us(
                chip_profile,
                batch_size=batch_size,
                prompt_len=prompt_len,
                decode_passes=decode_passes,
                hidden_size=hidden_size,
                ffn_hidden_size=ffn_hidden_size,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
            )
        )
    elif prefill_layer_compute_us is None or decode_layer_compute_us is None:
        raise ValueError(
            "Explicit prefill_layer_compute_us and decode_layer_compute_us are required "
            "when no chip_profile is given"
        )

    for name, value in (
        ("prefill_layer_compute_us", prefill_layer_compute_us),
        ("decode_layer_compute_us", decode_layer_compute_us),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")

    if pipelined_kv or concurrent_requests != 1 or request_interarrival_us is not None:
        raise ValueError("Only one batch with bulk KV handoff is supported")

    if num_kv_heads <= 0 or num_kv_heads % 4 != 0:
        raise ValueError("num_kv_heads must be positive and divisible by TP=4")
    if hidden_size <= 0 or head_dim <= 0:
        raise ValueError("hidden_size and head_dim must be positive")

    p_us = prefill_layer_compute_us
    d_us = decode_layer_compute_us
    p_attn_us = p_us // 2
    p_mlp_us = p_us - p_attn_us
    d_attn_us = d_us // 2
    d_mlp_us = d_us - d_attn_us

    element_bytes = 2  # BF16 activations and KV state.
    prefill_tp_bytes = batch_size * prompt_len * hidden_size * element_bytes
    decode_tp_bytes = batch_size * hidden_size * element_bytes

    kv_bytes_per_rank = (
        batch_size
        * prompt_len
        * num_layers
        * 2  # K and V
        * (num_kv_heads // 4)
        * head_dim
        * element_bytes
    )

    prefill_ranks = [0, 1, 2, 3]
    decode_ranks = [4, 5, 6, 7]
    events: list[Event] = []
    last: dict[int, list[int]] = {}

    def append(
        kind: EventType,
        rank: int,
        name: str,
        phase: str,
        *,
        dependencies: list[int] | None = None,
        **fields: Any,
    ) -> int:
        ev = Event(
            event_id=len(events),
            event_type=kind,
            rank=rank,
            name=name,
            phase=phase,
            dependencies=list(
                last.get(rank, []) if dependencies is None else dependencies
            ),
            **fields,
        )
        events.append(ev)
        last[rank] = [ev.event_id]
        return ev.event_id

    def append_tp_ring(
        ranks: list[int], label: str, phase: str, total_bytes: int
    ) -> None:
        chunk = total_bytes // 4
        for step in range(6):  # 2 * (4 - 1) ring steps
            # Both operations use the previous step's frontier, not each other.
            previous = {rank: list(last.get(rank, [])) for rank in ranks}
            completed: dict[int, list[int]] = {rank: [] for rank in ranks}
            for i, src in enumerate(ranks):
                dst = ranks[(i + 1) % 4]
                tag = f"{label}_ring{step}_{src}_{dst}"
                send_id = append(
                    EventType.SEND,
                    src,
                    f"{tag}_s",
                    phase,
                    dependencies=previous[src],
                    src=src,
                    dst=dst,
                    bytes=chunk,
                    tag=tag,
                )
                recv_id = append(
                    EventType.RECV,
                    dst,
                    f"{tag}_r",
                    phase,
                    dependencies=previous[dst],
                    src=src,
                    dst=dst,
                    bytes=chunk,
                    tag=tag,
                )
                completed[src].append(send_id)
                completed[dst].append(recv_id)
            # Later steps and post-collective work wait for both local operations.
            last.update(completed)

    # 1. Prefill (Ranks 0..3)
    for layer in range(num_layers):
        for r in prefill_ranks:
            append(
                EventType.COMPUTE,
                r,
                f"prefill_L{layer}_attn_compute",
                "prefill",
                duration_us=p_attn_us,
            )
        append_tp_ring(
            prefill_ranks, f"prefill_L{layer}_attn", "prefill", prefill_tp_bytes
        )
        for r in prefill_ranks:
            append(
                EventType.COMPUTE,
                r,
                f"prefill_L{layer}_mlp_compute",
                "prefill",
                duration_us=p_mlp_us,
            )
        append_tp_ring(
            prefill_ranks, f"prefill_L{layer}_mlp", "prefill", prefill_tp_bytes
        )

    # 2. KV-Cache Handoff (0->4, 1->5, 2->6, 3->7)
    for p_rank, d_rank in zip(prefill_ranks, decode_ranks):
        tag = f"kv_xfer_{p_rank}_{d_rank}"
        append(
            EventType.SEND,
            p_rank,
            f"{tag}_s",
            "prefill",
            src=p_rank,
            dst=d_rank,
            bytes=kv_bytes_per_rank,
            tag=tag,
        )
        append(
            EventType.RECV,
            d_rank,
            f"{tag}_r",
            "prefill",
            src=p_rank,
            dst=d_rank,
            bytes=kv_bytes_per_rank,
            tag=tag,
        )

    # 3. Decode (Ranks 4..7)
    for step in range(1, decode_passes + 1):
        for layer in range(num_layers):
            for r in decode_ranks:
                append(
                    EventType.COMPUTE,
                    r,
                    f"dec{step}_L{layer}_attn_compute",
                    "decode",
                    duration_us=d_attn_us,
                )
            append_tp_ring(
                decode_ranks, f"dec{step}_L{layer}_attn", "decode", decode_tp_bytes
            )
            for r in decode_ranks:
                append(
                    EventType.COMPUTE,
                    r,
                    f"dec{step}_L{layer}_mlp_compute",
                    "decode",
                    duration_us=d_mlp_us,
                )
            append_tp_ring(
                decode_ranks, f"dec{step}_L{layer}_mlp", "decode", decode_tp_bytes
            )
        for dst in decode_ranks[1:]:
            tag = f"dec{step}_tok_4_{dst}"
            append(
                EventType.SEND,
                4,
                f"{tag}_s",
                "decode",
                src=4,
                dst=dst,
                bytes=batch_size * 4,
                tag=tag,
            )
            append(
                EventType.RECV,
                dst,
                f"{tag}_r",
                "decode",
                src=4,
                dst=dst,
                bytes=batch_size * 4,
                tag=tag,
            )

    trace = EventTrace(
        num_ranks=8,
        events=events,
        parameters={
            "workload": "disaggregated_4p4d",
            "num_layers": num_layers,
            "batch_size": batch_size,
            "prompt_len": prompt_len,
            "decode_passes": decode_passes,
            "total_output_tokens": decode_passes + 1,
            "hidden_size": hidden_size,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "kv_element_bytes": element_bytes,
            "kv_bytes_per_rank": kv_bytes_per_rank,
            "prefill_layer_compute_us": p_us,
            "decode_layer_compute_us": d_us,
            "compute_model": (
                "roofline" if roofline_metadata is not None else "explicit_synthetic"
            ),
            "compute_segmentation": "attention_compute -> attention_ring -> mlp_compute -> mlp_ring",
            "compute_split": "equal_integer_us_attention_floor_mlp_remainder",
            "prefill_attention_compute_us": p_attn_us,
            "prefill_mlp_compute_us": p_mlp_us,
            "decode_attention_compute_us": d_attn_us,
            "decode_mlp_compute_us": d_mlp_us,
            **(
                {"roofline": roofline_metadata}
                if roofline_metadata is not None
                else {}
            ),
        },
    )
    trace.validate()
    return trace


def build_development_trace() -> EventTrace:
    """Build a tiny example validation workload."""
    return build_disaggregated_4p4d(
        num_layers=1,
        batch_size=1,
        prompt_len=16,
        decode_passes=1,
        hidden_size=8192,
        num_kv_heads=8,
        head_dim=128,
        prefill_layer_compute_us=10,
        decode_layer_compute_us=2,
    )
