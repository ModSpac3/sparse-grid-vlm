"""Wrapper that plugs into an existing HF VLM and applies hierarchical merging
at specified layers.
"""

from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn as nn

from .hooks import install_probes, AttentionProbe
from .merge import hierarchical_merge
from .routing import text_to_vision_importance


@dataclass
class SGVLMConfig:
    # Layer indices to apply merging at (ascending). After merging, the
    # downstream attention operates on the reduced token set.
    merge_layers: List[int] = field(default_factory=lambda: [2, 6, 15])
    # Fraction of visual tokens to keep at each merge layer.
    keep_ratios: List[float] = field(default_factory=lambda: [0.5, 0.25, 0.1])
    # Shape of the visual token grid (LLaVA 1.5 uses 24x24 = 576 patches).
    grid_h: int = 24
    grid_w: int = 24

    def __post_init__(self):
        assert len(self.merge_layers) == len(self.keep_ratios), (
            "merge_layers and keep_ratios must have same length"
        )


class SparseGridWrapper:
    """Wraps a HuggingFace VLM so each forward pass applies hierarchical merging.

    Not an nn.Module — it's a lightweight glue object that hooks the underlying
    model so we don't need to modify transformers' internals.
    """

    def __init__(self, vlm: nn.Module, config: Optional[SGVLMConfig] = None):
        self.vlm = vlm
        self.config = config or SGVLMConfig()
        self.probes: List[AttentionProbe] = install_probes(vlm, self.config.merge_layers)

    @torch.no_grad()
    def generate(self, inputs: dict, vision_span: slice, text_span: slice, **gen_kwargs):
        """Call generate() with merging applied at the configured layers.

        Args:
            inputs: dict of input ids, attention mask, pixel values (as usual).
            vision_span: slice of visual token positions in the final sequence.
            text_span: slice of text token positions.
        """
        # First: prime the probes with output_attentions=True.
        # (generate() will set this via the underlying config.)
        self.vlm.config.output_attentions = True
        try:
            return self.vlm.generate(**inputs, **gen_kwargs)
        finally:
            self.vlm.config.output_attentions = False

    def plan_merges(self, vision_span: slice, text_span: slice):
        """Post-hoc: using captured probe attn, compute (tokens, anchors) per stage.

        Used offline for visualization and debugging.
        """
        grid_h, grid_w = self.config.grid_h, self.config.grid_w
        V = grid_h * grid_w

        plans = []
        for probe, ratio in zip(self.probes, self.config.keep_ratios):
            if probe.attn is None:
                continue
            imp = text_to_vision_importance(probe.attn, text_span, vision_span)
            k = max(1, int(ratio * V))
            plans.append({"importance": imp, "keep_k": k})
            V = k  # later stages operate on already-merged tokens
        return plans
