from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .cmr import CredibilityMassRepair
from .config import ModelConfig


class VISTA(nn.Module):
    """VISTA with M1/IRD and M2/CMR."""

    def __init__(self, in_features: int, classes: int, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = nn.Sequential(
            nn.Linear(in_features, cfg.hidden),
            nn.LayerNorm(cfg.hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.layer = CredibilityMassRepair(cfg.hidden, cfg)
        self.classifier = nn.Linear(cfg.hidden, classes)
        self.epoch = 0
        self._base_hidden: Optional[Tensor] = None
        self._repair_hidden: Optional[Tensor] = None
        self._blend_gate_cache: Optional[Tensor] = None
        self._base_logits: Optional[Tensor] = None
        self._repair_logits: Optional[Tensor] = None
        self._final_hidden_cache: Optional[Tensor] = None
        self._node_risk_cache: Optional[Tensor] = None
        self._detection_loss: Optional[Tensor] = None
        self._counterfactual_loss: Optional[Tensor] = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.encoder.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        self.layer.reset_parameters()
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = max(0, int(epoch))
        if self.epoch < self.cfg.repair_start:
            progress = 0.0
        else:
            progress = min(1.0, (self.epoch - self.cfg.repair_start + 1) / max(1, self.cfg.repair_ramp))
        self.layer.set_progress(progress)

    @staticmethod
    def _membership_exists(nodes: Tensor, edges: Tensor, sorted_keys: Tensor, num_edges: int) -> Tensor:
        query = nodes * num_edges + edges
        pos = torch.searchsorted(sorted_keys, query)
        valid = pos < sorted_keys.numel()
        safe = pos.clamp_max(sorted_keys.numel() - 1)
        return valid & (sorted_keys[safe] == query)

    def _corrupt(self, index: Tensor) -> Tuple[Tensor, Tensor]:
        row, col = index.long()
        count = row.numel()
        target = torch.zeros(count, device=row.device, dtype=torch.bool)
        if count < 2 or self.cfg.noise_ratio <= 0 or self.cfg.noise_max_changes <= 0:
            return index, target
        num_edges = int(col.max().item()) + 1
        pairs = max(1, min(self.cfg.noise_max_changes, math.ceil(count * self.cfg.noise_ratio)) // 2)
        pool = max(pairs * 16, pairs)
        left = torch.randint(0, count, (pool,), device=row.device)
        right = torch.randint(0, count, (pool,), device=row.device)
        keys = torch.sort(row * num_edges + col).values
        valid = (left != right) & (row[left] != row[right]) & (col[left] != col[right])
        valid &= ~self._membership_exists(row[left], col[right], keys, num_edges)
        valid &= ~self._membership_exists(row[right], col[left], keys, num_edges)
        selected = []
        used = set()
        for l, r in zip(left[valid].cpu().tolist(), right[valid].cpu().tolist()):
            if l in used or r in used:
                continue
            used.update((l, r))
            selected.append((l, r))
            if len(selected) == pairs:
                break
        if not selected:
            return index, target
        li = torch.tensor([p[0] for p in selected], device=row.device)
        ri = torch.tensor([p[1] for p in selected], device=row.device)
        out = row.clone()
        temp = out[li].clone()
        out[li] = out[ri]
        out[ri] = temp
        target[li] = target[ri] = True
        return torch.stack((out, col)), target

    @staticmethod
    def _balanced_bce(logit: Tensor, target: Tensor, valid: Tensor) -> Optional[Tensor]:
        if not bool(valid.any()):
            return None
        y = target[valid].to(logit.dtype)
        z = logit[valid]
        positive = y.sum()
        negative = y.numel() - positive
        weight = (negative / positive.clamp_min(1)).clamp(1, 20)
        return F.binary_cross_entropy_with_logits(z, y, pos_weight=weight)

    def _detection(self, output, target: Tensor) -> Tensor:
        primal = self._balanced_bce(output.primal_logit, target, output.primal_available)
        dual = self._balanced_bce(output.dual_logit, target, output.dual_available)
        terms = [x for x in (primal, dual) if x is not None]
        return torch.stack(terms).mean() if terms else output.risk_logit.sum() * 0

    def _blend(self, base: Tensor, repair: Tensor, risk) -> Tuple[Tensor, Tensor]:
        if self.epoch < self.cfg.blend_start:
            alpha = torch.zeros(base.size(0), device=base.device, dtype=base.dtype)
            return base, alpha
        progress = min(1.0, (self.epoch - self.cfg.blend_start + 1) / max(1, self.cfg.blend_ramp))
        risk_gate = torch.sigmoid((risk.node_risk.clamp(0, 1) - self.cfg.node_risk_tau) / self.cfg.node_risk_temp)
        confidence = self.cfg.blend_conf_floor + (1 - self.cfg.blend_conf_floor) * risk.node_dual_confidence.clamp(0, 1)
        agreement = self.cfg.blend_agreement_floor + (1 - self.cfg.blend_agreement_floor) * (1 - risk.node_disagreement.clamp(0, 1))
        alpha = (self.cfg.blend_max * progress * risk_gate * confidence * agreement).clamp(0, self.cfg.blend_max)
        return base + alpha[:, None] * (repair - base), alpha

    def forward(self, data):
        x = F.dropout(data.x, p=self.cfg.feature_dropout, training=self.training)
        encoded = self.encoder(x)
        base = self.layer(encoded, data.hyperedge_index, repair=False)
        
        _ = self.layer(encoded, data.hyperedge_index, repair=True, use_cmr=False)
        repaired = self.layer(encoded, data.hyperedge_index, repair=True, use_cmr=True)
        final_hidden, blend_gate = self._blend(base.node, repaired.node, repaired.risk)

        if self.training and self.cfg.dropout > 0:
            keep = 1 - self.cfg.dropout
            mask = torch.empty_like(base.node).bernoulli_(keep).div_(keep)
        else:
            mask = torch.ones_like(base.node)
        base_logits = self.classifier(base.node * mask)
        repair_logits = self.classifier(repaired.node * mask)
        final_logits = self.classifier(final_hidden * mask)

        zero = final_logits.sum() * 0
        detection = zero
        counterfactual = zero
        if self.training:
            noisy_index, target = self._corrupt(data.hyperedge_index)
            noisy = self.layer(self.encoder(x), noisy_index, repair=True, risk_mode="primal")
            detection = self._detection(noisy.risk, target)
            noisy_logits = self.classifier(noisy.node * mask)
            teacher = base_logits.detach()
            confidence = F.softmax(teacher, dim=-1).max(-1).values
            selected = confidence >= self.cfg.teacher_conf_tau
            if not bool(selected.any()):
                selected = torch.ones_like(confidence, dtype=torch.bool)
            t = self.cfg.counterfactual_temp
            counterfactual = F.kl_div(
                F.log_softmax(noisy_logits[selected] / t, dim=-1),
                F.softmax(teacher[selected] / t, dim=-1),
                reduction="batchmean",
            ) * (t * t)

        self._base_hidden = base.node
        self._repair_hidden = repaired.node
        self._blend_gate_cache = blend_gate
        self._base_logits = base_logits
        self._repair_logits = repair_logits
        self._final_hidden_cache = final_hidden
        self._node_risk_cache = repaired.risk.node_risk
        self._detection_loss = detection
        self._counterfactual_loss = counterfactual
        return final_logits, repaired.edge


    @property
    def base_hidden(self) -> Tensor:
        """Node representations from the uncorrected base path."""
        if self._base_hidden is None:
            raise RuntimeError("forward() must run before base_hidden is accessed")
        return self._base_hidden

    @property
    def repair_hidden(self) -> Tensor:
        """Node representations after CMR repair."""
        if self._repair_hidden is None:
            raise RuntimeError("forward() must run before repair_hidden is accessed")
        return self._repair_hidden

    @property
    def blend_gate(self) -> Tensor:
        """Detached-safe center coefficient on the Base-to-Repaired path."""
        if self._blend_gate_cache is None:
            raise RuntimeError("forward() must run before blend_gate is accessed")
        return self._blend_gate_cache

    @property
    def final_hidden(self) -> Tensor:
        """Node representations immediately before the linear classifier."""
        if self._final_hidden_cache is None:
            raise RuntimeError("forward() must run before final_hidden is accessed")
        return self._final_hidden_cache

    @property
    def node_risk(self) -> Tensor:
        """IRD node-level risk associated with the current final representation."""
        if self._node_risk_cache is None:
            raise RuntimeError("forward() must run before node_risk is accessed")
        return self._node_risk_cache

    def auxiliary_loss(self, labels: Tensor, train_mask: Tensor) -> Tensor:
        if self._base_logits is None or self._repair_logits is None:
            return self.classifier.weight.sum() * 0
        mask = train_mask.bool()
        base_ce = F.cross_entropy(self._base_logits[mask], labels[mask])
        repair_ce = F.cross_entropy(self._repair_logits[mask], labels[mask])
        return (
            self.cfg.detection_weight * self._detection_loss
            + self.cfg.counterfactual_weight * self._counterfactual_loss
            + self.cfg.repair_ce_weight * repair_ce
            + self.cfg.base_ce_weight * base_ce
        )

