import torch
import torch.nn.functional as F

from ts_kv_video.sdpa_logmass import log_mass_scaled_dot_product_attention
from ts_kv_video.temporal_salience import TemporalSalienceScorer
from ts_kv_video.ts_kv_cache import TemporalSalienceKVCache


def test_log_mass_sdpa_matches_uncompressed_softmax():
    """Merging 3 identical keys into 1 anchor with w=3 matches exact uncompressed attention."""
    torch.manual_seed(0)
    q = torch.randn(1, 4, 2, 16)
    k_dup = torch.randn(1, 2, 1, 16)
    k_other = torch.randn(1, 2, 2, 16)
    v_dup = torch.randn(1, 2, 3, 16)
    v_other = torch.randn(1, 2, 2, 16)

    k_full = torch.cat([k_dup.expand(-1, -1, 3, -1), k_other], dim=2)
    v_full = torch.cat([v_dup, v_other], dim=2)
    out_full = log_mass_scaled_dot_product_attention(
        q, k_full, v_full, log_mass_bias=None, is_causal=False
    )

    k_comp = torch.cat([k_dup, k_other], dim=2)
    v_comp = torch.cat([v_dup.mean(dim=2, keepdim=True), v_other], dim=2)
    masses = torch.tensor([[[3.0, 1.0, 1.0]]]).expand(1, 2, 3)
    log_bias = torch.log(masses).unsqueeze(2)
    out_comp = log_mass_scaled_dot_product_attention(
        q, k_comp, v_comp, log_mass_bias=log_bias, is_causal=False
    )

    assert torch.allclose(out_full, out_comp, atol=1e-5)


def test_motion_invariance_and_rare_event_lock():
    """A 1-patch camera pan yields ~0 motion; a sudden novel patch triggers rare_lock_mask."""
    torch.manual_seed(42)
    scorer = TemporalSalienceScorer(neighborhood_radius=1, mad_kappa=2.5)
    # Coherent background with small variation, mirroring a static video scene
    base = F.normalize(torch.ones(1, 6, 6, 32) + 0.05 * torch.randn(1, 6, 6, 32), dim=-1)
    scorer.score_chunk(base)

    panned = torch.roll(base, shifts=1, dims=2)
    panned[0, 3, 3] = -panned[0, 3, 3]
    out = scorer.score_chunk(panned)

    anomaly_idx = 3 * 6 + 3
    interior_normal_idx = 2 * 6 + 2
    assert out.motion_scores[interior_normal_idx] < 1e-4
    assert out.motion_scores[anomaly_idx] > 0.5
    assert bool(out.rare_lock_mask[anomaly_idx].item()) is True


def test_kv_cache_bounds_memory_and_layer_budget_sum():
    """Streaming 10 chunks stays strictly within per-layer budget and preserves total budget."""
    torch.manual_seed(7)
    num_layers, total_budget = 4, 800
    cache = TemporalSalienceKVCache(
        num_layers=num_layers,
        total_visual_budget=total_budget,
        min_layer_budget=100,
        sink_size=4,
        recent_window=16,
    )

    for _ in range(10):
        n_new = 40
        k = torch.randn(1, 2, n_new, 16)
        v = torch.randn(1, 2, n_new, 16)
        q = torch.randn(1, 4, n_new, 16)
        sigs = F.normalize(torch.randn(1, n_new, 32), dim=-1)
        mot = torch.rand(1, n_new)
        nov = torch.rand(1, n_new)
        lock = torch.zeros(1, n_new, dtype=torch.bool)
        lock[0, 5] = True

        for l in range(num_layers):
            k_out, v_out, _ = cache.update_and_compress(l, k, v, q, sigs, mot, nov, lock)
            assert k_out.shape[2] <= cache.budget_allocator.budget_for(l)
            assert k_out.shape == v_out.shape

    assert sum(cache.budget_allocator.get_budgets()) == total_budget
