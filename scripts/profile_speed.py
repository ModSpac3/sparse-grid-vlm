"""Compare wall-clock throughput: dense VLM vs sparse-grid merging.

Measures tok/sec on a fixed batch of images+prompts.
"""

import argparse
import time

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM

from sgvlm.model import SparseGridWrapper
from sgvlm.configs import preset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="llava-hf/llava-1.5-7b-hf")
    p.add_argument("--image", required=True)
    p.add_argument("--preset", default="light")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def bench(model, processor, image, prompt, max_new, runs, warmup, device):
    inputs = processor(prompt, image, return_tensors="pt").to(device)
    with torch.no_grad():
        for _ in range(warmup):
            model.generate(**inputs, max_new_tokens=max_new)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        total_new = 0
        for _ in range(runs):
            out = model.generate(**inputs, max_new_tokens=max_new)
            total_new += out.shape[1] - inputs["input_ids"].shape[1]
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    return total_new / dt, dt / runs


def main():
    args = parse_args()
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16).to(args.device).eval()

    image = Image.open(args.image).convert("RGB")
    prompt = "USER: <image>\nDescribe this image in detail.\nASSISTANT:"

    print("=== dense baseline ===")
    tok_s, lat = bench(model, processor, image, prompt, args.max_new_tokens, args.runs, args.warmup, args.device)
    print(f"  {tok_s:.1f} tok/s  ({lat*1000:.1f} ms/generation)")

    config = preset(args.preset)
    _ = SparseGridWrapper(model.language_model if hasattr(model, "language_model") else model, config)

    print(f"=== sparse-grid ({args.preset}) ===")
    tok_s, lat = bench(model, processor, image, prompt, args.max_new_tokens, args.runs, args.warmup, args.device)
    print(f"  {tok_s:.1f} tok/s  ({lat*1000:.1f} ms/generation)")


if __name__ == "__main__":
    main()
