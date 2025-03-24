"""Evaluate a VLM with sparse-grid merging on a JSON-encoded benchmark.

Expected input format: a list of dicts with fields {image, question, answer}.
"""

import argparse
import json
from pathlib import Path
from typing import List

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM

from sgvlm.model import SparseGridWrapper, SGVLMConfig


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="llava-hf/llava-1.5-7b-hf")
    p.add_argument("--dataset", required=True, help="path to JSON with items")
    p.add_argument("--out", required=True)
    p.add_argument("--max-items", type=int, default=None)
    p.add_argument("--keep-ratios", nargs="+", type=float, default=[0.5, 0.25, 0.1])
    p.add_argument("--merge-layers", nargs="+", type=int, default=[2, 6, 15])
    p.add_argument("--baseline", action="store_true", help="no merging (dense VLM)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-new-tokens", type=int, default=64)
    return p.parse_args()


def load_items(path: str) -> List[dict]:
    with open(path) as f:
        return json.load(f)


def main():
    args = parse_args()

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16).to(args.device)
    model.eval()

    if not args.baseline:
        config = SGVLMConfig(
            merge_layers=args.merge_layers,
            keep_ratios=args.keep_ratios,
        )
        wrapper = SparseGridWrapper(model.language_model if hasattr(model, "language_model") else model, config)
    else:
        wrapper = None

    items = load_items(args.dataset)
    if args.max_items:
        items = items[: args.max_items]

    results = []
    for it in items:
        img = Image.open(it["image"]).convert("RGB")
        prompt = f"USER: <image>\n{it['question']}\nASSISTANT:"
        inputs = processor(prompt, img, return_tensors="pt").to(args.device)

        with torch.no_grad():
            if wrapper is None:
                ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
            else:
                # Slices would come from processor metadata; placeholder here.
                ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)

        answer = processor.decode(ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        results.append({**it, "predicted": answer})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {args.out} ({len(results)} items)")


if __name__ == "__main__":
    main()
