"""Hierarchical patch merging.

The key idea in this repo. Rather than discarding low-importance visual
tokens outright (which is what plain top-k pruning does), we merge them
into their nearest high-importance neighbors — so low-importance regions
are still represented, just at coarser granularity.

Given a flat sequence of V visual tokens arranged as an H x W grid, we:

  1. Rank tokens by importance (from the cross-attention with text).
  2. Declare the top-k most important tokens "anchors".
  3. For every other token, assign it to the anchor with the lowest L2
     distance in the grid. (Distance in image space, not feature space —
     we want spatial coherence.)
  4. Average-pool each group of (anchor + assigned neighbors) into one
     super-patch token.

The result: k super-patches that *cover the entire image* but with
variable resolution — dense around objects the question mentions,
coarse on background.
"""

from typing import Tuple

import torch


def grid_coords(num_patches: int, grid_h: int, grid_w: int, device) -> torch.Tensor:
    """Return (num_patches, 2) float coordinates in a [0, 1] x [0, 1] box."""
    assert num_patches == grid_h * grid_w, f"{num_patches} != {grid_h}*{grid_w}"
    ys = torch.linspace(0, 1, grid_h, device=device)
    xs = torch.linspace(0, 1, grid_w, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([yy.flatten(), xx.flatten()], dim=-1)


def hierarchical_merge(
    tokens: torch.Tensor,       # (B, V, D)
    importance: torch.Tensor,   # (B, V)
    grid_h: int,
    grid_w: int,
    keep_k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Merge low-importance tokens into their nearest anchor.

    Returns:
        merged_tokens: (B, keep_k, D)
        assignment: (B, V) long — which anchor each input token went to (0..k-1).
    """
    B, V, D = tokens.shape
    assert importance.shape == (B, V), f"importance shape {importance.shape}, expected {(B, V)}"
    if keep_k >= V:
        # Nothing to merge — return as-is with identity assignment.
        return tokens, torch.arange(V, device=tokens.device).expand(B, -1).clone()

    coords = grid_coords(V, grid_h, grid_w, tokens.device)  # (V, 2)

    merged = torch.zeros(B, keep_k, D, device=tokens.device, dtype=tokens.dtype)
    counts = torch.zeros(B, keep_k, device=tokens.device, dtype=tokens.dtype)
    assignment = torch.zeros(B, V, dtype=torch.long, device=tokens.device)

    # Anchor indices via batched topk
    # +1e-9 breaks ties deterministically (important for tests / reproducibility)
    perturbed = importance + 1e-9 * torch.arange(V, device=importance.device, dtype=importance.dtype)
    _, anchor_idx = perturbed.topk(keep_k, dim=-1)  # (B, k)
    anchor_idx, _ = anchor_idx.sort(dim=-1)

    # Gather anchor coordinates: (B, k, 2)
    anchor_coords = coords.unsqueeze(0).expand(B, -1, -1).gather(
        1, anchor_idx.unsqueeze(-1).expand(-1, -1, 2)
    )

    # Distance: (B, V, k) = |(B, V, 1, 2) - (B, 1, k, 2)|
    d = (coords.unsqueeze(0).unsqueeze(2) - anchor_coords.unsqueeze(1)).pow(2).sum(-1)
    nearest = d.argmin(dim=-1)  # (B, V)
    assignment = nearest

    # Scatter-add into merged tokens and counts per batch item.
    # Using batched index_add via flattened offset trick.
    batch_offset = torch.arange(B, device=tokens.device).unsqueeze(1) * keep_k
    flat_idx = (nearest + batch_offset).flatten()        # (B*V,)
    flat_tokens = tokens.reshape(B * V, D)
    merged = torch.zeros(B * keep_k, D, device=tokens.device, dtype=tokens.dtype)
    merged.index_add_(0, flat_idx, flat_tokens)
    counts = torch.zeros(B * keep_k, device=tokens.device, dtype=tokens.dtype)
    counts.index_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=tokens.dtype))

    merged = merged.reshape(B, keep_k, D) / counts.reshape(B, keep_k).unsqueeze(-1).clamp(min=1.0)
    return merged, assignment
