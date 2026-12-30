from __future__ import annotations

import math
from typing import List

import torch


class LayerBudgetAllocator:
    """Dynamically distributes B_total visual KV slots across L layers by attention entropy."""

    def __init__(
        self,
        num_layers: int,
        total_visual_budget: int,
        min_layer_budget: int = 128,
        temperature: float = 0.25,
        ema_alpha: float = 0.2,
    ) -> None:
        if total_visual_budget < num_layers * min_layer_budget:
            raise ValueError("total_visual_budget must be >= num_layers * min_layer_budget.")
        self.num_layers = num_layers
        self.total_budget = total_visual_budget
        self.min_budget = min_layer_budget
        self.temperature = temperature
        self.ema_alpha = ema_alpha

        self.layer_entropy_ema = torch.full((num_layers,), 0.5, dtype=torch.float32)
        self._initialized = [False] * num_layers

    @torch.no_grad()
    def update_layer_entropy(self, layer_idx: int, attn_weights: torch.Tensor) -> None:
        n_vis = attn_weights.shape[-1]
        if n_vis <= 1:
            return
        p = attn_weights.float().mean(dim=0)
        p = p / (p.sum() + 1e-8)
        h = -(p * torch.log(p.clamp(min=1e-12))).sum() / math.log(n_vis)
        h_val = float(h.clamp(0.0, 1.0).item())

        if not self._initialized[layer_idx]:
            self.layer_entropy_ema[layer_idx] = h_val
            self._initialized[layer_idx] = True
        else:
            self.layer_entropy_ema[layer_idx] = (
                (1.0 - self.ema_alpha) * self.layer_entropy_ema[layer_idx]
                + self.ema_alpha * h_val
            )

    def get_budgets(self) -> List[int]:
        extra = self.total_budget - self.num_layers * self.min_budget
        weights = torch.softmax(self.layer_entropy_ema / self.temperature, dim=0)
        raw = weights * extra
        floors = torch.floor(raw).long()
        remainder = int(extra - int(floors.sum().item()))

        if remainder > 0:
            frac = raw - floors.float()
            top_idx = torch.topk(frac, k=remainder).indices
            floors[top_idx] += 1

        return [self.min_budget + int(floors[l].item()) for l in range(self.num_layers)]

    def budget_for(self, layer_idx: int) -> int:
        return self.get_budgets()[layer_idx]
