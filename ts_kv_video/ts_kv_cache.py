from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from .layer_budget import LayerBudgetAllocator


def _minmax_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xmin = x.min(dim=-1, keepdim=True).values
    xmax = x.max(dim=-1, keepdim=True).values
    span = xmax - xmin
    return torch.where(span > eps, (x - xmin) / (span + eps), torch.zeros_like(x))


@dataclass
class LayerKVState:
    keys: torch.Tensor
    values: torch.Tensor
    masses: torch.Tensor
    vis_sigs: torch.Tensor
    motion: torch.Tensor
    novelty: torch.Tensor
    rare_lock: torch.Tensor


class TemporalSalienceKVCache:
    """Training-free, GQA-aware streaming Video-LLM KV cache with RoPE-safe anchor merging."""

    def __init__(
        self,
        num_layers: int,
        total_visual_budget: int,
        min_layer_budget: int = 128,
        sink_size: int = 8,
        recent_window: int = 64,
        obs_window: int = 32,
        lambda_att: float = 0.45,
        lambda_mot: float = 0.30,
        lambda_nov: float = 0.25,
        merge_sim_threshold: float = 0.85,
        max_rare_lock_ratio: float = 0.20,
    ) -> None:
        self.num_layers = num_layers
        self.sink_size = sink_size
        self.recent_window = recent_window
        self.obs_window = obs_window
        self.lambda_att = lambda_att
        self.lambda_mot = lambda_mot
        self.lambda_nov = lambda_nov
        self.merge_sim_threshold = merge_sim_threshold
        self.max_rare_lock_ratio = max_rare_lock_ratio

        self.budget_allocator = LayerBudgetAllocator(
            num_layers=num_layers,
            total_visual_budget=total_visual_budget,
            min_layer_budget=min_layer_budget,
        )
        self.layers: List[Optional[LayerKVState]] = [None] * num_layers

    def get_log_mass_bias(self, layer_idx: int) -> Optional[torch.Tensor]:
        state = self.layers[layer_idx]
        if state is None:
            return None
        return torch.log(state.masses.clamp(min=1.0)).unsqueeze(2)

    @torch.no_grad()
    def _windowed_gqa_attention(
        self,
        q_obs: torch.Tensor,
        keys: torch.Tensor,
        masses: torch.Tensor,
    ) -> torch.Tensor:
        bsz, h_q, w, d_h = q_obs.shape
        h_kv = keys.shape[1]
        g = h_q // h_kv

        q_grp = q_obs.view(bsz, h_kv, g, w, d_h)
        k_t = keys.unsqueeze(2).transpose(-1, -2)
        logits = torch.matmul(q_grp.float(), k_t.float()) / (d_h ** 0.5)

        log_w = torch.log(masses.float().clamp(min=1.0)).unsqueeze(2).unsqueeze(3)
        probs = torch.softmax(logits + log_w, dim=-1)
        return probs.mean(dim=(2, 3))

    @torch.no_grad()
    def update_and_compress(
        self,
        layer_idx: int,
        new_keys: torch.Tensor,
        new_values: torch.Tensor,
        q_chunk: torch.Tensor,
        new_vis_sigs: torch.Tensor,
        new_motion: torch.Tensor,
        new_novelty: torch.Tensor,
        new_rare_lock: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, h_kv, n_new, _ = new_keys.shape
        device, dtype = new_keys.device, new_keys.dtype
        new_masses = torch.ones((bsz, h_kv, n_new), device=device, dtype=torch.float32)

        prev = self.layers[layer_idx]
        if prev is None:
            state = LayerKVState(
                keys=new_keys,
                values=new_values,
                masses=new_masses,
                vis_sigs=new_vis_sigs,
                motion=new_motion.float(),
                novelty=new_novelty.float(),
                rare_lock=new_rare_lock.bool(),
            )
        else:
            state = LayerKVState(
                keys=torch.cat([prev.keys, new_keys], dim=2),
                values=torch.cat([prev.values, new_values], dim=2),
                masses=torch.cat([prev.masses, new_masses], dim=2),
                vis_sigs=torch.cat([prev.vis_sigs, new_vis_sigs], dim=1),
                motion=torch.cat([prev.motion, new_motion.float()], dim=1),
                novelty=torch.cat([prev.novelty, new_novelty.float()], dim=1),
                rare_lock=torch.cat([prev.rare_lock, new_rare_lock.bool()], dim=1),
            )

        w_obs = min(self.obs_window, q_chunk.shape[2])
        q_obs = q_chunk[:, :, -w_obs:, :]
        attn_util = self._windowed_gqa_attention(q_obs, state.keys, state.masses)
        self.budget_allocator.update_layer_entropy(layer_idx, attn_util[0])

        budget = self.budget_allocator.budget_for(layer_idx)
        seq_len = state.keys.shape[2]
        if seq_len <= budget:
            self.layers[layer_idx] = state
            return state.keys, state.values, torch.log(state.masses.clamp(min=1.0)).unsqueeze(2)

        assert bsz == 1, "Streaming Video-LLM inference assumes batch size B=1."
        sink_end = min(self.sink_size, seq_len)
        rec_start = max(sink_end, seq_len - self.recent_window)
        protected_count = sink_end + (seq_len - rec_start)
        keep_mid_budget = max(1, budget - protected_count)

        if rec_start <= sink_end:
            self.layers[layer_idx] = state
            return state.keys, state.values, torch.log(state.masses.clamp(min=1.0)).unsqueeze(2)

        mid_indices = torch.arange(sink_end, rec_start, device=device)
        att_mid = attn_util[0, :, sink_end:rec_start].mean(dim=0)
        mot_mid = state.motion[0, sink_end:rec_start]
        nov_mid = state.novelty[0, sink_end:rec_start]
        lock_mid = state.rare_lock[0, sink_end:rec_start]

        psi = (
            self.lambda_att * _minmax_norm(att_mid)
            + self.lambda_mot * _minmax_norm(mot_mid)
            + self.lambda_nov * _minmax_norm(nov_mid)
        )

        max_locked = int(keep_mid_budget * self.max_rare_lock_ratio)
        if lock_mid.any() and max_locked > 0:
            lock_pos = torch.nonzero(lock_mid, as_tuple=False).squeeze(-1)
            if lock_pos.numel() > max_locked:
                surprise_locked = 0.5 * (mot_mid[lock_pos] + nov_mid[lock_pos])
                top_lock = torch.topk(surprise_locked, k=max_locked).indices
                lock_pos = lock_pos[top_lock]
            psi = psi.clone()
            psi[lock_pos] = psi[lock_pos] + 10.0

        n_mid = mid_indices.numel()
        if n_mid <= keep_mid_budget:
            self.layers[layer_idx] = state
            return state.keys, state.values, torch.log(state.masses.clamp(min=1.0)).unsqueeze(2)

        order = torch.argsort(psi, descending=True)
        keep_local = order[:keep_mid_budget]
        evict_local = order[keep_mid_budget:]

        keep_mid_global = mid_indices[keep_local]
        evict_global = mid_indices[evict_local]

        sink_idx = torch.arange(0, sink_end, device=device)
        rec_idx = torch.arange(rec_start, seq_len, device=device)
        kept_global = torch.cat([sink_idx, torch.sort(keep_mid_global).values, rec_idx], dim=0)

        kept_keys = state.keys[:, :, kept_global, :].clone()
        kept_vals = state.values[:, :, kept_global, :].clone()
        kept_masses = state.masses[:, :, kept_global].clone()
        kept_sigs = state.vis_sigs[:, kept_global, :].clone()
        kept_mot = state.motion[:, kept_global].clone()
        kept_nov = state.novelty[:, kept_global].clone()
        kept_lock = state.rare_lock[:, kept_global].clone()

        anchor_start = sink_end
        anchor_sigs = kept_sigs[0, anchor_start:, :].float()
        evict_sigs = state.vis_sigs[0, evict_global, :].float()

        if anchor_sigs.numel() > 0 and evict_sigs.numel() > 0:
            sim_mat = torch.matmul(evict_sigs, anchor_sigs.T)
            best_sim, best_anc_rel = sim_mat.max(dim=-1)
            merge_mask = best_sim >= self.merge_sim_threshold

            if merge_mask.any():
                m_evict_idx = evict_global[merge_mask]
                m_anc_idx = best_anc_rel[merge_mask] + anchor_start

                ev_vals = state.values[0, :, m_evict_idx, :].float()
                ev_mass = state.masses[0, :, m_evict_idx].float()

                weighted_kept_v = kept_vals[0].float() * kept_masses[0].unsqueeze(-1)
                weighted_ev_v = ev_vals * ev_mass.unsqueeze(-1)

                idx_mass = m_anc_idx.unsqueeze(0).expand(h_kv, -1)
                idx_val = idx_mass.unsqueeze(-1).expand(-1, -1, kept_vals.shape[-1])

                new_masses = kept_masses[0].clone()
                new_masses.scatter_add_(1, idx_mass, ev_mass)

                weighted_kept_v.scatter_add_(1, idx_val, weighted_ev_v)
                kept_vals[0] = (weighted_kept_v / new_masses.unsqueeze(-1).clamp(min=1.0)).to(dtype)
                kept_masses[0] = new_masses

        self.layers[layer_idx] = LayerKVState(
            keys=kept_keys,
            values=kept_vals,
            masses=kept_masses,
            vis_sigs=kept_sigs,
            motion=kept_mot,
            novelty=kept_nov,
            rare_lock=kept_lock,
        )
        return kept_keys, kept_vals, torch.log(kept_masses.clamp(min=1.0)).unsqueeze(2)
