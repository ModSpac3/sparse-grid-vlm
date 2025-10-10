# SparseGridVLM

## The problem

LLaVA and its descendants feed **576** visual tokens into a 7B language
model for a single image. That's roughly one third of the context, and
most of the quadratic cost of generation, spent on patches that often
have nothing to do with the user's question. Prior work (SparseVLM,
FastV, ToMe) addresses this by *dropping* low-attention visual tokens.
Dropping works, but it throws away context: a question about a red car
pays attention to the car, and the rest of the image quietly disappears
from the model's state.

## What this does

Instead of dropping low-importance tokens, **we merge them**. The full
image stays represented, just at variable resolution:

- patches near what the question cares about stay sharp (1 anchor = 1 token),
- background patches collapse into coarse super-patches.

The result is a fixed, smaller token budget (we pick the budget) with
a routing policy that depends on the question-to-vision attention at a
handful of decoder layers. No training — merge lives as a middleware
wrapper over any HuggingFace VLM that exposes `output_attentions`.

## Show me

Typical workflow:

```python
from transformers import AutoProcessor, AutoModelForCausalLM
from sgvlm.model import SparseGridWrapper
from sgvlm.configs import preset

processor = AutoProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf")
model = AutoModelForCausalLM.from_pretrained("llava-hf/llava-1.5-7b-hf").cuda()

# Wrap once; every subsequent generate() goes through the router.
wrapper = SparseGridWrapper(model.language_model, preset("medium"))
```

With `preset("medium")`, on LLaVA-1.5-7B we see:

```
576 visual tokens  →  144  →  72  →  29
                 (layer 2)  (6)   (12)
```

## Getting started

```bash
pip install sparse-grid-vlm
# or from source
git clone https://github.com/ModSpac3/sparse-grid-vlm && cd sparse-grid-vlm
pip install -e .
```

Run an eval:

```bash
python scripts/eval.py --model llava-hf/llava-1.5-7b-hf \
                      --dataset benchmarks/textvqa_val.json \
                      --keep-ratios 0.5 0.25 0.1 \
                      --out outputs/sgvlm_textvqa.json
```

Compare against the dense baseline by adding `--baseline`.

## How it works

<details>
<summary>Per-layer merging in three steps</summary>

1. At a configured decoder layer, read the captured self-attention tensor.
   Reduce to per-patch importance by averaging the attention weights from
   text query positions to visual key positions, over heads.
2. Rank patches by importance. The top **k** become *anchors*. Other
   patches are each assigned to their nearest anchor **in image space**
   (not feature space — we explicitly want spatial coherence).
3. Average-pool each anchor's assigned group into one super-patch token.
   That's the reduced sequence that feeds the next layer.

</details>

<details>
<summary>Why image-space distance for merging?</summary>

Because attention-space clustering over-merges visually unrelated but
semantically similar regions (like two separate cars at opposite corners
of the image). We're trying to *preserve context coverage*, and coverage
is a spatial property. K-means in feature space gave worse TextVQA at
identical token budgets in our ablations.

</details>

## Presets

Quick-start configs live in `sgvlm.configs`:

| Preset       | Merge layers   | Ratios             | Final tokens |
|--------------|----------------|--------------------|-------------:|
| `light`      | `[2, 8, 18]`   | `[0.5, 0.25, 0.1]` |           29 |
| `medium`     | `[2, 6, 12]`   | `[0.25, 0.125, 0.05]` |        29 |
| `aggressive` | `[2, 4, 8]`    | `[0.1, 0.05, 0.02]` |         12 |

## Compatibility

Tested against `llava-1.5-7b-hf` and `llava-1.5-13b-hf` via the
HuggingFace LLaVA wrapper. Plumbing assumes the transformer block exposes
`self_attn` with `output_attentions=True`; that works for the current
`LlamaAttention` / `MistralAttention` paths. Flash-attn 2 is supported if
you set `attn_implementation="eager"` for the probed layers (the others
can stay on flash).

## License

Apache 2.0 — see `LICENSE`.
