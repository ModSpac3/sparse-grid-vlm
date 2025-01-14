"""Attention hooks for LLaVA-ish VLMs.

Installs a forward hook on specified transformer layers that captures the
attention weights. Later the router uses those to decide which visual tokens
to keep.

Assumes the hidden states have visual tokens in a contiguous span. We get
those bounds from the tokenizer / image-processor output (image_token_id runs).
"""

from typing import List

import torch
import torch.nn as nn


class AttentionProbe:
    """Records the most recent attention tensor from a given layer."""

    def __init__(self):
        self.attn: torch.Tensor | None = None

    def __call__(self, module, input_, output):
        # Most HF transformer blocks return (hidden, attn_weights) when
        # output_attentions=True is set.
        if isinstance(output, tuple) and len(output) > 1 and output[1] is not None:
            self.attn = output[1].detach()


def install_probes(model: nn.Module, layer_indices: List[int]) -> List[AttentionProbe]:
    probes = []
    # Assumes model has a .model.layers list (LLaMA / Vicuna convention).
    layers = model.model.layers
    for i in layer_indices:
        probe = AttentionProbe()
        layers[i].self_attn.register_forward_hook(probe)
        probes.append(probe)
    return probes
