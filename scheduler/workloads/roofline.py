"""First-order roofline compute model for disaggregated Llama inference.

This module estimates the per-layer compute time (in microseconds) for the
prefill and decode phases of a dense Llama-style Transformer, using the classic
roofline bound:

    t_layer = max(t_compute, t_memory)
    t_compute = flops_per_layer / (peak_flops * mfu)
    t_memory  = bytes_moved_per_layer / (hbm_bytes_per_s * hbm_eff)

It is a *first-order analytical* model, not a cycle-level simulation. Every term
maps to a published hardware or model number so that each estimate is auditable.
A cycle-accurate systolic-array model (for example SCALE-Sim) is a documented
future-work upgrade; the roofline bound is the standard first approximation used
in distributed-ML system co-design.

Scope and simplifications (each justified):

- Dense Transformer FLOP count. Attention and MLP per-layer FLOPs use the
  standard 2*N multiply-add convention. Source: common Transformer FLOP
  accounting (e.g. Kaplan et al. 2020 scaling-laws appendix; Chinchilla
  6*N*D training estimate implies 2*N*D forward). We count forward-only FLOPs
  because inference has no backward pass.
- max(compute, memory) ignores imperfect overlap and treats the layer as fully
  pipelined to the dominant bound. This upper-bounds achievable throughput and
  is the defining assumption of the roofline model.
- mfu (model FLOPs utilization) < 1 captures that real kernels never reach peak
  FLOPs. hbm_eff < 1 captures that memory controllers never reach peak HBM
  bandwidth. Both are standard efficiency knobs.
- Prefill processes all prompt tokens per layer and is compute-bound; decode
  processes one token per step per layer and is memory-bound because it must
  re-read weights and the KV cache. This prefill/decode asymmetry is a known
  property of autoregressive inference, not an artifact of this model.
- Weights are counted as bytes moved in the memory term using the per-layer
  parameter share. No weights are allocated or executed; the simulator treats
  all tensors as metadata.

Durations are returned as non-negative integer microseconds to match the trace
format, which stores integer per-event budgets. A minimum of 1 us is applied to
any positive estimate so that a real layer never rounds to a zero-duration event.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChipProfile:
    """Hardware inputs for the roofline model.

    peak_flops_per_s: sustained peak compute in FLOP/s at the serving precision
        (for example BF16 or FP8). This is the vendor peak, scaled later by mfu.
    hbm_bytes_per_s: peak HBM bandwidth in bytes/s, scaled later by hbm_eff.
    mfu: fraction of peak FLOPs actually achieved (0 < mfu <= 1).
    hbm_eff: fraction of peak HBM bandwidth actually achieved (0 < hbm_eff <= 1).

    Convert vendor numbers to base SI units before constructing this object:
        TFLOP/s -> * 1e12 FLOP/s
        TB/s    -> * 1e12 bytes/s   (vendors quote decimal TB/s)
    Record the source, units, and directionality wherever you build a profile.
    """

    name: str
    peak_flops_per_s: float
    hbm_bytes_per_s: float
    mfu: float = 0.5
    hbm_eff: float = 0.75

    def __post_init__(self) -> None:
        if self.peak_flops_per_s <= 0 or self.hbm_bytes_per_s <= 0:
            raise ValueError("peak_flops_per_s and hbm_bytes_per_s must be positive")
        if not 0 < self.mfu <= 1:
            raise ValueError("mfu must be in (0, 1]")
        if not 0 < self.hbm_eff <= 1:
            raise ValueError("hbm_eff must be in (0, 1]")


@dataclass(frozen=True)
class LayerCost:
    """Breakdown of one roofline layer estimate, for logging and the report."""

    phase: str
    flops: float
    bytes_moved: float
    t_compute_us: float
    t_memory_us: float
    bound: str  # "compute" or "memory"
    duration_us: int


def _per_layer_param_bytes(
    hidden_size: int,
    ffn_hidden_size: int,
    num_kv_heads: int,
    num_heads: int,
    head_dim: int,
    weight_bytes: int,
) -> float:
    """Approximate per-layer weight bytes for a GQA dense Transformer layer.

    Attention projections: Q is (hidden x num_heads*head_dim); K and V are each
    (hidden x num_kv_heads*head_dim) under grouped-query attention; the output
    projection is (num_heads*head_dim x hidden). MLP uses gate, up, and down
    projections of size (hidden x ffn) each (SwiGLU-style, as in Llama).
    """
    q = hidden_size * num_heads * head_dim
    k = hidden_size * num_kv_heads * head_dim
    v = hidden_size * num_kv_heads * head_dim
    o = num_heads * head_dim * hidden_size
    attn_params = q + k + v + o
    mlp_params = 3 * hidden_size * ffn_hidden_size  # gate, up, down
    return (attn_params + mlp_params) * weight_bytes


def _attention_matmul_flops(tokens: int, hidden_size: int) -> float:
    """Forward FLOPs for the attention projections over `tokens` tokens.

    Uses 2 FLOPs per multiply-add. The four projections (Q, K, V, O) together
    are approximated as 4 * (2 * tokens * hidden^2); the score and context
    matmuls add a sequence-dependent term handled by the caller when needed.
    """
    return 4 * 2 * tokens * hidden_size * hidden_size


def _mlp_matmul_flops(tokens: int, hidden_size: int, ffn_hidden_size: int) -> float:
    """Forward FLOPs for the three MLP projections over `tokens` tokens."""
    return 3 * 2 * tokens * hidden_size * ffn_hidden_size


def _us(seconds: float) -> int:
    """Convert seconds to integer microseconds with a 1 us floor for any work."""
    micros = seconds * 1e6
    if micros <= 0:
        return 0
    return max(1, round(micros))


def prefill_layer_cost(
    profile: ChipProfile,
    *,
    batch_size: int,
    prompt_len: int,
    hidden_size: int,
    ffn_hidden_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    weight_bytes: int = 2,
    kv_bytes: int = 2,
) -> LayerCost:
    """Roofline cost of one prefill layer (processes all prompt tokens).

    Prefill reads the layer weights once and processes `batch_size * prompt_len`
    tokens, so it is normally compute-bound. The score/context matmuls add a
    term proportional to prompt_len^2.
    """
    tokens = batch_size * prompt_len
    proj_flops = _attention_matmul_flops(tokens, hidden_size) + _mlp_matmul_flops(
        tokens, hidden_size, ffn_hidden_size
    )
    # Attention score + context matmuls: 2 * (2 * batch * heads * seq^2 * head_dim).
    attn_scores = 2 * 2 * batch_size * num_heads * prompt_len * prompt_len * head_dim
    flops = proj_flops + attn_scores

    param_bytes = _per_layer_param_bytes(
        hidden_size, ffn_hidden_size, num_kv_heads, num_heads, head_dim, weight_bytes
    )
    # Activations read/written plus KV written for the whole prompt.
    act_bytes = tokens * hidden_size * weight_bytes
    kv_written = batch_size * prompt_len * 2 * num_kv_heads * head_dim * kv_bytes
    bytes_moved = param_bytes + act_bytes + kv_written

    t_compute = flops / (profile.peak_flops_per_s * profile.mfu)
    t_memory = bytes_moved / (profile.hbm_bytes_per_s * profile.hbm_eff)
    bound = "compute" if t_compute >= t_memory else "memory"
    return LayerCost(
        phase="prefill",
        flops=flops,
        bytes_moved=bytes_moved,
        t_compute_us=t_compute * 1e6,
        t_memory_us=t_memory * 1e6,
        bound=bound,
        duration_us=_us(max(t_compute, t_memory)),
    )


def decode_layer_cost(
    profile: ChipProfile,
    *,
    batch_size: int,
    context_len: int,
    hidden_size: int,
    ffn_hidden_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    weight_bytes: int = 2,
    kv_bytes: int = 2,
) -> LayerCost:
    """Roofline cost of one decode layer (processes one new token per sequence).

    Decode processes `batch_size` tokens but still reads the full layer weights
    and the whole KV cache of length `context_len`, so it is normally
    memory-bound. This is the asymmetry that makes decode latency-sensitive.
    """
    tokens = batch_size
    proj_flops = _attention_matmul_flops(tokens, hidden_size) + _mlp_matmul_flops(
        tokens, hidden_size, ffn_hidden_size
    )
    # One query token attends to the full context: 2 * (2 * batch * heads * ctx * head_dim).
    attn_scores = 2 * 2 * batch_size * num_heads * context_len * head_dim
    flops = proj_flops + attn_scores

    param_bytes = _per_layer_param_bytes(
        hidden_size, ffn_hidden_size, num_kv_heads, num_heads, head_dim, weight_bytes
    )
    act_bytes = tokens * hidden_size * weight_bytes
    # The dominant decode memory cost: re-reading the KV cache for the context.
    kv_read = batch_size * context_len * 2 * num_kv_heads * head_dim * kv_bytes
    bytes_moved = param_bytes + act_bytes + kv_read

    t_compute = flops / (profile.peak_flops_per_s * profile.mfu)
    t_memory = bytes_moved / (profile.hbm_bytes_per_s * profile.hbm_eff)
    bound = "compute" if t_compute >= t_memory else "memory"
    return LayerCost(
        phase="decode",
        flops=flops,
        bytes_moved=bytes_moved,
        t_compute_us=t_compute * 1e6,
        t_memory_us=t_memory * 1e6,
        bound=bound,
        duration_us=_us(max(t_compute, t_memory)),
    )
