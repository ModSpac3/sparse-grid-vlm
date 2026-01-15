"""Baseline: SparseVLM-style top-k token pruning.

At chosen decoder layers, we look at the cross-attention of text tokens to
visual tokens and keep only the top-k most attended visual tokens.
"""

import torch
import torch.nn.functional as F


def text_to_vision_importance(
    attn_weights: torch.Tensor,  # (B, H, Q, K)
    text_span: slice,
    vision_span: slice,
) -> torch.Tensor:
    """Aggregate attention from text query positions to visual key positions.

    Returns (B, V) importance scores for the V visual tokens.
    """
    # average over heads + over the text query positions
    # attn_weights[:, :, q, k]
    tv = attn_weights[:, :, text_span, vision_span]  # (B, H, |text|, |vision|)
    # mean over heads & text -> (B, |vision|)
    return tv.mean(dim=(1, 2))


def top_k_mask(scores: torch.Tensor, k: int) -> torch.Tensor:
    """scores: (B, V) -> mask (B, V) with exactly k ones per row."""
    B, V = scores.shape
    k = min(k, V)
    _, idx = scores.topk(k, dim=-1)
    mask = torch.zeros_like(scores)
    mask.scatter_(1, idx, 1.0)
    return mask


def softmax_temperature_scores(
    attn_weights: torch.Tensor,
    text_span: slice,
    vision_span: slice,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Alternate importance scorer: softmax over visual keys at given temperature.

    Lower temperature = peakier importance (more anchor concentration on
    question-relevant patches). Higher = more uniform (good for "describe
    the image" type prompts).
    """
    tv = attn_weights[:, :, text_span, vision_span]
    agg = tv.mean(dim=(1, 2))  # (B, V)
    return torch.softmax(agg / temperature, dim=-1)
