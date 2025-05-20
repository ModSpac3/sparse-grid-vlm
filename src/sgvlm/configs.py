"""Budget presets.

Three ready-to-use keep ratios based on what I've tried. Numbers are the
fraction of visual tokens that survive each stage. For LLaVA-1.5 these
reduce 576 tokens to {288, 144, 58}, {144, 72, 29}, {58, 29, 12}.
"""

from .model import SGVLMConfig


def preset(name: str) -> SGVLMConfig:
    if name == "light":
        return SGVLMConfig(merge_layers=[2, 8, 18], keep_ratios=[0.5, 0.25, 0.1])
    if name == "medium":
        return SGVLMConfig(merge_layers=[2, 6, 12], keep_ratios=[0.25, 0.125, 0.05])
    if name == "aggressive":
        return SGVLMConfig(merge_layers=[2, 4, 8], keep_ratios=[0.1, 0.05, 0.02])
    raise ValueError(f"unknown preset: {name}")
