"""Render a PIL image with the merge assignment overlaid as colored regions.

Useful for sanity-checking that anchors end up where the question is asking
about (a red car, the person's face, etc.)
"""

from typing import Tuple

import numpy as np
import torch
from PIL import Image


def _distinct_colors(k: int) -> np.ndarray:
    """Generate k visually distinct RGB colors in (k, 3) uint8 array."""
    rng = np.random.default_rng(42)
    hues = np.linspace(0, 1, k + 1)[:k]
    # HSV -> RGB inline so we don't depend on matplotlib
    colors = []
    for h in hues:
        s, v = 0.65, 0.95
        i = int(h * 6) % 6
        f = h * 6 - int(h * 6)
        p = v * (1 - s)
        q = v * (1 - f * s)
        t = v * (1 - (1 - f) * s)
        rgb = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i]
        colors.append(rgb)
    colors = np.array(colors) * 255
    rng.shuffle(colors)
    return colors.astype(np.uint8)


def overlay_merge(
    image: Image.Image,
    assignment: torch.Tensor,   # (V,) ints in [0, k)
    grid_h: int,
    grid_w: int,
    alpha: float = 0.45,
) -> Image.Image:
    """Overlay the merge groups on the image. Each super-patch is a color."""
    V = assignment.numel()
    assert V == grid_h * grid_w

    k = int(assignment.max().item()) + 1
    colors = _distinct_colors(k)
    mask = colors[assignment.cpu().numpy()].reshape(grid_h, grid_w, 3)

    img_np = np.array(image.convert("RGB"))
    H, W = img_np.shape[:2]

    # Nearest-neighbor upsample of mask to image resolution
    ys = (np.linspace(0, grid_h - 1, H)).astype(np.int64)
    xs = (np.linspace(0, grid_w - 1, W)).astype(np.int64)
    mask_up = mask[ys[:, None], xs[None, :]]

    blend = (img_np * (1 - alpha) + mask_up * alpha).clip(0, 255).astype(np.uint8)
    return Image.fromarray(blend)
