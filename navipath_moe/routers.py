"""Patch-scoring primitives for the active NaviPath-CL architecture."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def summary_feats(Z: torch.Tensor, f_txt: torch.Tensor,
                  F_p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return fixed-width text/prototype evidence for each patch."""
    z = F.normalize(Z, dim=-1)
    text = z @ F.normalize(f_txt, dim=-1).t()
    prototypes = z @ F.normalize(F_p, dim=-1).t()
    text_prob = F.softmax(text, dim=-1)
    text_entropy = -(text_prob * (text_prob + 1e-9).log()).sum(-1, keepdim=True)
    features = torch.cat([
        text.amax(-1, keepdim=True),
        text_entropy,
        prototypes.amax(-1, keepdim=True),
        prototypes.mean(-1, keepdim=True),
    ], dim=-1)
    return features, text.amax(-1)


class MicroRouterV0(nn.Module):
    """Score every patch with the two-layer MLP used by NaviPath-CL."""

    def __init__(self, feat_dim: int = 512, hidden: int = 256, n_summary: int = 4):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim + n_summary, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, Z, f_txt, F_p):
        features, max_text_similarity = summary_feats(Z, f_txt, F_p)
        score = self.mlp(torch.cat([Z, features], dim=-1)).squeeze(-1)
        return score, max_text_similarity


def top_k_select(score: torch.Tensor, k: int) -> torch.Tensor:
    """Select the K highest-scoring patches; non-positive K means all."""
    n = score.shape[0]
    if k <= 0 or k >= n:
        return torch.arange(n, device=score.device)
    return torch.topk(score, k).indices
