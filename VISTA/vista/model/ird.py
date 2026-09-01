from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
from torch import Tensor

from .ops import RiskOutput, chunks, percentile, segment_sum


def _mlp(in_dim: int, hidden: int, out_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.LayerNorm(hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, out_dim),
    )


class IncidenceRiskDiagnosis(nn.Module):
    """M1: primal leave-one-out + dual context incidence-risk diagnosis."""

    def __init__(self, hidden: int, cfg) -> None:
        super().__init__()
        detector = cfg.detector_hidden
        self.chunk_size = cfg.chunk_size
        self.sample_size = cfg.percentile_sample
        self.exclude_singletons = cfg.dual_exclude_singletons
        self.dual_beta_max = cfg.dual_beta_max
        self.dual_only_scale = cfg.dual_only_scale
        self.dual_count_tau = cfg.dual_count_tau
        self.dual_var_tau = cfg.dual_var_tau
        self.utility_floor = cfg.utility_floor

        self.primal_head = _mlp(4 * hidden, detector, 1, cfg.dropout)
        self.dual_head = _mlp(4 * hidden, detector, 1, cfg.dropout)
        self.fusion_head = nn.Sequential(
            nn.Linear(7, cfg.fusion_hidden),
            nn.LayerNorm(cfg.fusion_hidden),
            nn.GELU(),
            nn.Linear(cfg.fusion_hidden, 1),
        )
        self.utility_head = nn.Sequential(
            nn.Linear(hidden + 4, cfg.utility_hidden),
            nn.LayerNorm(cfg.utility_hidden),
            nn.GELU(),
            nn.Linear(cfg.utility_hidden, 1),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for head in (self.primal_head, self.dual_head):
            nn.init.constant_(head[-1].bias, -2.0)
        self.fusion_head[-1].weight.data.mul_(0.05)
        self.fusion_head[-1].bias.data.fill_(-4.0)
        nn.init.zeros_(self.utility_head[-1].weight)
        nn.init.zeros_(self.utility_head[-1].bias)

    @staticmethod
    def _pair(a: Tensor, b: Tensor) -> Tensor:
        return torch.cat((a, b, (a - b).abs(), a * b), dim=-1)

    def _head(self, head: nn.Module, a: Tensor, b: Tensor) -> Tensor:
        return head(self._pair(a, b)).squeeze(-1)

    def forward(
        self,
        node: Tensor,
        edge: Tensor,
        row: Tensor,
        col: Tensor,
        num_nodes: int,
        num_edges: int,
        mode: str = "learned",
    ) -> RiskOutput:
        one = node.new_ones(row.numel())
        edge_size = segment_sum(one, col, num_edges)
        node_degree = segment_sum(one, row, num_nodes).clamp_min(1.0)

        primal_available = edge_size[col] > 1
        edge_sum = segment_sum(node[row], col, num_edges)
        primal_parts: List[Tensor] = []
        for start, end in chunks(row.numel(), self.chunk_size):
            n = node[row[start:end]]
            count = (edge_size[col[start:end]] - 1).clamp_min(1).unsqueeze(-1)
            context = (edge_sum[col[start:end]] - n) / count
            available = primal_available[start:end]
            context = torch.where(available.unsqueeze(-1), context, torch.zeros_like(context))
            primal_parts.append(self._head(self.primal_head, n, context))
        primal_logit = torch.cat(primal_parts)

        natural = edge_size[col] > 1 if self.exclude_singletons else torch.ones_like(row, dtype=torch.bool)
        natural_f = natural.to(node.dtype)
        natural_count = segment_sum(natural_f, row, num_nodes)
        edge_sum_at_node = node.new_zeros((num_nodes, node.size(1)))
        edge_sq_at_node = node.new_zeros((num_nodes, node.size(1)))
        for start, end in chunks(row.numel(), self.chunk_size):
            values = edge[col[start:end]]
            weight = natural_f[start:end].unsqueeze(-1)
            edge_sum_at_node.index_add_(0, row[start:end], values * weight)
            edge_sq_at_node.index_add_(0, row[start:end], values.square() * weight)

        dual_parts: List[Tensor] = []
        confidence_parts: List[Tensor] = []
        available_parts: List[Tensor] = []
        for start, end in chunks(row.numel(), self.chunk_size):
            current = edge[col[start:end]]
            current_natural = natural_f[start:end].unsqueeze(-1)
            count_raw = natural_count[row[start:end]] - natural_f[start:end]
            available = count_raw > 0
            count = count_raw.clamp_min(1).unsqueeze(-1)
            context = (edge_sum_at_node[row[start:end]] - current * current_natural) / count
            second = (edge_sq_at_node[row[start:end]] - current.square() * current_natural) / count
            variance = (second - context.square()).clamp_min(0).mean(-1)
            context = torch.where(available.unsqueeze(-1), context, torch.zeros_like(context))
            dual_parts.append(self._head(self.dual_head, current, context))
            coverage = 1 - torch.exp(-count_raw.clamp_min(0) / self.dual_count_tau)
            consistency = torch.exp(-variance / self.dual_var_tau)
            confidence_parts.append(coverage * consistency * available.to(node.dtype))
            available_parts.append(available)

        dual_logit = torch.cat(dual_parts)
        dual_confidence = torch.cat(confidence_parts)
        dual_available = torch.cat(available_parts)
        primal_score = torch.sigmoid(primal_logit)
        dual_score = torch.sigmoid(dual_logit)

        fusion_features = torch.stack(
            (
                primal_score,
                dual_score,
                (primal_score - dual_score).abs(),
                primal_available.to(node.dtype),
                dual_available.to(node.dtype),
                percentile(torch.log1p(node_degree[row]), self.sample_size).to(node.dtype),
                percentile(torch.log1p(edge_size[col]), self.sample_size).to(node.dtype),
            ),
            dim=-1,
        )
        beta = self.dual_beta_max * torch.sigmoid(self.fusion_head(fusion_features).squeeze(-1))
        beta = beta * dual_confidence
        both = primal_available & dual_available
        only_primal = primal_available & ~dual_available
        only_dual = dual_available & ~primal_available
        provisional = torch.zeros_like(primal_score)
        provisional = torch.where(only_primal, primal_score, provisional)
        provisional = torch.where(both, primal_score + beta * (dual_score - primal_score), provisional)
        provisional = torch.where(only_dual, self.dual_only_scale * dual_confidence * dual_score, provisional)

        node_primal = segment_sum(primal_score, row, num_nodes) / node_degree
        node_dual = segment_sum(dual_score, row, num_nodes) / node_degree
        node_disagreement = segment_sum((primal_score - dual_score).abs(), row, num_nodes) / node_degree
        node_dual_conf = segment_sum(dual_confidence, row, num_nodes) / node_degree
        utility = torch.cat(
            (node, node_primal[:, None], node_dual[:, None], node_disagreement[:, None], node_dual_conf[:, None]),
            dim=-1,
        )
        utility = self.utility_floor + (1 - self.utility_floor) * torch.sigmoid(self.utility_head(utility).squeeze(-1))
        available = primal_available | dual_available
        if mode == "dual":
            risk = (1 - dual_confidence.clamp(0, 1)) * dual_available.to(node.dtype)
        else:
            risk = (provisional * utility[row]).clamp(0, 1) * available.to(node.dtype)
        risk_logit = torch.where(
            available,
            torch.logit(risk.clamp(1e-6, 1 - 1e-6)),
            torch.zeros_like(risk),
        )
        return RiskOutput(
            risk_logit=risk_logit,
            risk=risk,
            primal_logit=primal_logit,
            dual_logit=dual_logit,
            primal_available=primal_available,
            dual_available=dual_available,
            dual_confidence=dual_confidence,
            node_risk=segment_sum(risk, row, num_nodes) / node_degree,
            node_dual_confidence=node_dual_conf,
            node_disagreement=node_disagreement,
        )
