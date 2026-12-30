from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


@dataclass
class ChunkSalienceOutput:
    motion_scores: torch.Tensor     # [N_vis] in [0, 2]
    novelty_scores: torch.Tensor    # [N_vis] in [0, 2]
    rare_lock_mask: torch.Tensor    # [N_vis] bool


class TemporalSalienceScorer:
    """
    Computes ego-motion-tolerant temporal innovation (Delta) and long-horizon episodic
    novelty (nu) against an online EMA background prototype bank, plus MAD rare-event locking.
    """

    def __init__(
        self,
        num_prototypes: int = 16,
        ema_decay: float = 0.95,
        neighborhood_radius: int = 1,
        mad_kappa: float = 3.0,
        eps: float = 1e-6,
    ) -> None:
        self.num_prototypes = num_prototypes
        self.ema_decay = ema_decay
        self.radius = neighborhood_radius
        self.mad_kappa = mad_kappa
        self.eps = eps

        self.prev_frame_grid: Optional[torch.Tensor] = None
        self.prototypes: Optional[torch.Tensor] = None
        self.proto_count: int = 0

    def reset(self) -> None:
        self.prev_frame_grid = None
        self.prototypes = None
        self.proto_count = 0

    @torch.no_grad()
    def _compute_motion_residual(
        self, cur_grid: torch.Tensor, prev_grid: torch.Tensor
    ) -> torch.Tensor:
        h_p, w_p, d = cur_grid.shape
        k = 2 * self.radius + 1

        prev_chw = prev_grid.permute(2, 0, 1).unsqueeze(0)
        unfolded = F.unfold(prev_chw, kernel_size=k, padding=self.radius)
        neighbors = unfolded.squeeze(0).view(d, k * k, h_p * w_p).permute(2, 1, 0)
        cur_flat = cur_grid.reshape(h_p * w_p, 1, d)

        cos_sim = (cur_flat * neighbors).sum(dim=-1)
        max_sim = cos_sim.max(dim=-1).values.clamp(-1.0, 1.0)
        return 1.0 - max_sim

    @torch.no_grad()
    def _score_and_update_prototypes(self, unit_tokens: torch.Tensor) -> torch.Tensor:
        n, _ = unit_tokens.shape
        device, dtype = unit_tokens.device, unit_tokens.dtype

        if self.prototypes is None:
            idx = torch.linspace(
                0, max(0, n - 1), steps=min(self.num_prototypes, n), device=device
            ).long()
            self.prototypes = unit_tokens[idx].clone()
            self.proto_count = self.prototypes.shape[0]
            sim = torch.matmul(unit_tokens, self.prototypes.T).clamp(-1.0, 1.0)
            return 1.0 - sim.max(dim=-1).values

        sim = torch.matmul(
            unit_tokens, self.prototypes.to(device=device, dtype=dtype).T
        ).clamp(-1.0, 1.0)
        max_sim, assign = sim.max(dim=-1)
        novelty = 1.0 - max_sim

        if self.proto_count < self.num_prototypes:
            far_idx = int(novelty.argmax().item())
            if float(novelty[far_idx].item()) > 0.35:
                self.prototypes = torch.cat(
                    [
                        self.prototypes.to(device=device, dtype=dtype),
                        unit_tokens[far_idx : far_idx + 1],
                    ],
                    dim=0,
                )
                self.proto_count = self.prototypes.shape[0]
                return novelty

        bg_mask = novelty < 0.45
        if bg_mask.any():
            bg_tokens = unit_tokens[bg_mask]
            bg_assign = assign[bg_mask]
            protos = self.prototypes.to(device=device, dtype=dtype).clone()
            for c in range(protos.shape[0]):
                c_mask = bg_assign == c
                if c_mask.any():
                    centroid = bg_tokens[c_mask].mean(dim=0)
                    updated = self.ema_decay * protos[c] + (1.0 - self.ema_decay) * centroid
                    protos[c] = F.normalize(updated, dim=0, eps=self.eps)
            self.prototypes = protos

        return novelty

    @torch.no_grad()
    def score_chunk(self, frame_patches: torch.Tensor) -> ChunkSalienceOutput:
        t_chunk, h_p, w_p, d = frame_patches.shape
        unit_frames = F.normalize(frame_patches.float(), dim=-1, eps=self.eps)

        motion_list = []
        for t in range(t_chunk):
            cur_grid = unit_frames[t]
            if self.prev_frame_grid is None:
                motion_list.append(torch.full((h_p * w_p,), 0.5, device=cur_grid.device))
            else:
                motion_list.append(
                    self._compute_motion_residual(
                        cur_grid, self.prev_frame_grid.to(cur_grid.device)
                    )
                )
            self.prev_frame_grid = cur_grid.detach()

        motion = torch.cat(motion_list, dim=0)
        flat_tokens = unit_frames.reshape(-1, d)
        novelty = self._score_and_update_prototypes(flat_tokens)

        surprise = 0.5 * (motion + novelty)
        med = surprise.median()
        mad = (surprise - med).abs().median()
        sigma_rob = 1.4826 * mad
        if float(sigma_rob.item()) < 1e-4:
            rare_lock = surprise > (med + 0.35)
        else:
            rare_lock = surprise > (med + self.mad_kappa * sigma_rob)

        return ChunkSalienceOutput(
            motion_scores=motion,
            novelty_scores=novelty,
            rare_lock_mask=rare_lock,
        )
