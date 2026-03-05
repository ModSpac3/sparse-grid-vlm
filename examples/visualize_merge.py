"""Visualize the merge assignment for a random image + synthetic importance."""

import argparse

import torch
from PIL import Image

from sgvlm.merge import hierarchical_merge
from sgvlm.visualize import overlay_merge


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="merge_overlay.png")
    p.add_argument("--grid", type=int, default=24)
    p.add_argument("--keep-k", type=int, default=32)
    args = p.parse_args()

    grid = args.grid
    V = grid * grid

    # Synthetic "importance" with a Gaussian bump near (0.3, 0.7) — pretend
    # the model attended to that region.
    ys = torch.linspace(0, 1, grid)
    xs = torch.linspace(0, 1, grid)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    cy, cx = 0.3, 0.7
    importance = torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 0.05).flatten().unsqueeze(0)

    tokens = torch.randn(1, V, 16)
    _, assignment = hierarchical_merge(tokens, importance, grid, grid, args.keep_k)

    img = Image.open(args.image).convert("RGB")
    out = overlay_merge(img, assignment[0], grid, grid)
    out.save(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
