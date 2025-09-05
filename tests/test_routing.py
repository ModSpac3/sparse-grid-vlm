import torch

from sgvlm.routing import top_k_mask, text_to_vision_importance


def test_top_k_mask():
    scores = torch.tensor([[0.1, 0.9, 0.3, 0.8], [0.7, 0.2, 0.5, 0.1]])
    mask = top_k_mask(scores, k=2)
    # Should keep the 2 highest scores per row
    assert mask.sum(dim=-1).tolist() == [2.0, 2.0]
    assert mask[0, 1].item() == 1.0  # the 0.9
    assert mask[0, 3].item() == 1.0  # the 0.8
    assert mask[1, 0].item() == 1.0  # the 0.7


def test_top_k_mask_capped_at_v():
    scores = torch.tensor([[0.1, 0.9]])
    mask = top_k_mask(scores, k=5)
    assert mask.sum().item() == 2  # can't keep more than V


def test_text_to_vision_importance_shape():
    B, H, Q, K = 1, 8, 10, 20
    attn = torch.rand(B, H, Q, K)
    imp = text_to_vision_importance(attn, text_span=slice(5, 10), vision_span=slice(0, 5))
    assert imp.shape == (1, 5)
    assert (imp >= 0).all()
