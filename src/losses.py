"""Class-weighted cross-entropy and R-Drop symmetric KL consistency loss."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def make_class_weights(labels, num_classes: int, beta: float = 0.5) -> torch.Tensor:
    """Sqrt-inverse-frequency class weights, normalized to mean 1.

    beta=0 returns uniform weights; beta=0.5 is the pre-specified setting used
    in the main "class-weight" experiments (not tuned on test).
    """
    counts = torch.bincount(labels.long(), minlength=num_classes).float().clamp_min(1.0)
    if beta <= 0:
        return torch.ones(num_classes)
    weights = (counts.sum() / (num_classes * counts)) ** beta
    return weights / weights.mean()


def symmetric_kl(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    """Symmetric KL between two sets of logits (R-Drop consistency term)."""
    logits_a = logits_a.float()
    logits_b = logits_b.float()
    log_pa = F.log_softmax(logits_a, dim=-1)
    log_pb = F.log_softmax(logits_b, dim=-1)
    pa, pb = log_pa.exp(), log_pb.exp()
    kl_ab = F.kl_div(log_pa, pb, reduction="batchmean", log_target=False)
    kl_ba = F.kl_div(log_pb, pa, reduction="batchmean", log_target=False)
    return 0.5 * (kl_ab + kl_ba)


def rdrop_loss(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor | None,
    labels: torch.Tensor,
    alpha: float = 0.0,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Supervised CE (+ activation-level symmetric KL if logits_b is given)."""
    ce_a = F.cross_entropy(logits_a.float(), labels, weight=class_weights)
    if logits_b is None or alpha <= 0:
        return ce_a
    ce_b = F.cross_entropy(logits_b.float(), labels, weight=class_weights)
    ce = 0.5 * (ce_a + ce_b)
    return ce + alpha * symmetric_kl(logits_a, logits_b)
