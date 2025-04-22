"""FLOPs accounting for attention layers over visual tokens.

Not a replacement for a proper profiler — this is a coarse estimate that
lets us plot "FLOPs-vs-accuracy" points for the README.
"""

from typing import List


def attention_flops(seq_len: int, hidden: int, num_heads: int) -> int:
    """QKV projection + softmax(QK^T)V + output projection for one layer."""
    head_dim = hidden // num_heads
    # Q, K, V projections: 3 * seq_len * hidden * hidden
    proj = 3 * seq_len * hidden * hidden
    # attn = softmax(Q @ K^T / sqrt(d)) — O(heads * seq^2 * head_dim) for QK^T
    attn = 2 * num_heads * seq_len * seq_len * head_dim
    # attn @ V: O(heads * seq^2 * head_dim)
    val = 2 * num_heads * seq_len * seq_len * head_dim
    # Output projection
    out = seq_len * hidden * hidden
    return proj + attn + val + out


def vlm_attention_flops(
    vision_tokens_per_stage: List[int],
    text_tokens: int,
    hidden: int,
    num_heads: int,
    num_layers: int,
    merge_layer_indices: List[int] | None = None,
) -> int:
    """Estimate attention FLOPs across all decoder layers, accounting for merges.

    vision_tokens_per_stage: list of (V_before_stage0, V_after_stage0, ..., V_final).
        Length must equal number of "segments" between merges + 1.
    """
    merge_layer_indices = merge_layer_indices or []
    total = 0
    stage = 0
    V = vision_tokens_per_stage[0]
    for layer in range(num_layers):
        seq = text_tokens + V
        total += attention_flops(seq, hidden, num_heads)
        if layer in merge_layer_indices:
            stage += 1
            V = vision_tokens_per_stage[min(stage, len(vision_tokens_per_stage) - 1)]
    return total


def speedup(baseline_flops: int, sparse_flops: int) -> float:
    return baseline_flops / max(1, sparse_flops)
