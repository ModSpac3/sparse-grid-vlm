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
    assert importance.shape == (B, V)
    assert keep_k <= V

    coords = grid_coords(V, grid_h, grid_w, tokens.device)  # (V, 2)

    merged = torch.zeros(B, keep_k, D, device=tokens.device, dtype=tokens.dtype)
    counts = torch.zeros(B, keep_k, device=tokens.device, dtype=tokens.dtype)
    assignment = torch.zeros(B, V, dtype=torch.long, device=tokens.device)

    for b in range(B):
        # Anchors
        _, anchor_idx = importance[b].topk(keep_k)
        anchor_idx = anchor_idx.sort().values  # stable order
        anchor_coords = coords[anchor_idx]  # (k, 2)

        # Distance of every token to every anchor: (V, k)
        d = torch.cdist(coords, anchor_coords)
        nearest = d.argmin(dim=-1)  # (V,) -> 0..k-1
        assignment[b] = nearest

        # Accumulate
        merged[b].index_add_(0, nearest, tokens[b])
        counts[b].index_add_(
            0,
            nearest,
            torch.ones(V, device=tokens.device, dtype=tokens.dtype),
        )

    merged = merged / counts.unsqueeze(-1).clamp(min=1.0)
    return merged, assignment
