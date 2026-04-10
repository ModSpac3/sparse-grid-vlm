import torch

from sgvlm.merge import hierarchical_merge, grid_coords


def test_merge_shape():
    torch.manual_seed(0)
    tokens = torch.randn(2, 36, 64)
    imp = torch.randn(2, 36)
    merged, assignment = hierarchical_merge(tokens, imp, grid_h=6, grid_w=6, keep_k=9)
    assert merged.shape == (2, 9, 64)
    assert assignment.shape == (2, 36)
    assert assignment.max() < 9
    assert assignment.min() >= 0


def test_merge_all_assigned():
    """Every input token must go to some anchor."""
    torch.manual_seed(1)
    tokens = torch.randn(1, 16, 8)
    imp = torch.randn(1, 16)
    _, assignment = hierarchical_merge(tokens, imp, grid_h=4, grid_w=4, keep_k=4)
    # At least every anchor has itself, so we should see values 0..3
    assert set(assignment.flatten().tolist()) <= {0, 1, 2, 3}


def test_merge_short_circuit():
    """When keep_k >= V, returns tokens unchanged."""
    tokens = torch.randn(1, 4, 8)
    imp = torch.randn(1, 4)
    out, _ = hierarchical_merge(tokens, imp, grid_h=2, grid_w=2, keep_k=4)
    assert torch.allclose(out, tokens)


def test_grid_coords_extents():
    coords = grid_coords(num_patches=9, grid_h=3, grid_w=3, device="cpu")
    assert coords.shape == (9, 2)
    assert coords[:, 0].min() == 0.0 and coords[:, 0].max() == 1.0
    assert coords[:, 1].min() == 0.0 and coords[:, 1].max() == 1.0


def test_merge_deterministic_on_tied_scores():
    """Equal importance across all patches should give a deterministic layout."""
    tokens = torch.randn(1, 16, 4)
    imp = torch.zeros(1, 16)  # all equal
    m1, a1 = hierarchical_merge(tokens, imp, 4, 4, keep_k=4)
    m2, a2 = hierarchical_merge(tokens, imp, 4, 4, keep_k=4)
    assert torch.equal(a1, a2)
    assert torch.allclose(m1, m2)
