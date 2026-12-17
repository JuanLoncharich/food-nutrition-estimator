"""Multi-label losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def asymmetric_loss(logits: torch.Tensor, targets: torch.Tensor, gamma_neg: float = 4.0,
                    gamma_pos: float = 0.0, clip: float = 0.05) -> torch.Tensor:
    """Asymmetric Loss (Ridnik et al., ICCV 2021), mean over all (sample, class) entries.

    With ~4 positives out of 96 classes per dish, most terms are easy negatives. ASL
    down-weights them with a focusing term (1 - p_neg)^gamma_neg and ignores negatives whose
    probability is already below `clip` (probability shifting). Positives keep plain BCE when
    gamma_pos = 0.
    """
    p = torch.sigmoid(logits.float())
    p_neg = (p - clip).clamp(min=0) if clip > 0 else p  # shifted probability for negatives
    loss_pos = targets * torch.log(p.clamp(min=1e-8)) * (1 - p) ** gamma_pos
    loss_neg = (1 - targets) * torch.log((1 - p_neg).clamp(min=1e-8)) * p_neg ** gamma_neg
    return -(loss_pos + loss_neg).mean()


def bce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits.float(), targets)


LOSSES = {"bce": bce, "asl": asymmetric_loss}
