from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .ird import IncidenceRiskDiagnosis
from .ops import LayerOutput, percentile, segment_softmax, segment_sum


class CredibilityMassRepair(nn.Module):
    """Base hypergraph propagation plus M1-driven M2 credibility-mass repair."""

    def __init__(self, hidden: int, cfg) -> None:
        super().__init__()
        self.cfg = cfg
        self.ird = IncidenceRiskDiagnosis(hidden, cfg)
        self.v2e_score = nn.Sequential(
            nn.Linear(hidden, cfg.detector_hidden),
            nn.LayerNorm(cfg.detector_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.detector_hidden, 1),
        )
        self.e2v_node = nn.Linear(hidden, cfg.detector_hidden, bias=False)
        self.e2v_edge = nn.Linear(hidden, cfg.detector_hidden, bias=False)
        self.e2v_norm = nn.LayerNorm(cfg.detector_hidden)
        self.e2v_dropout = nn.Dropout(cfg.dropout)
        self.e2v_out = nn.Linear(cfg.detector_hidden, 1)
        self.edge_message = nn.Linear(hidden, hidden, bias=False)
        self.output_norm = nn.LayerNorm(hidden)
        self.regime_head = nn.Sequential(
            nn.Linear(4, 16), nn.LayerNorm(16), nn.GELU(), nn.Linear(16, 1)
        )
        self.progress = 0.0
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.ird.reset_parameters()
        for module in (
            self.v2e_score,
            self.e2v_node,
            self.e2v_edge,
            self.e2v_norm,
            self.e2v_out,
            self.edge_message,
            self.output_norm,
            self.regime_head,
        ):
            for item in module.modules():
                if isinstance(item, nn.Linear):
                    nn.init.xavier_uniform_(item.weight)
                    if item.bias is not None:
                        nn.init.zeros_(item.bias)
                elif isinstance(item, nn.LayerNorm):
                    nn.init.ones_(item.weight)
                    nn.init.zeros_(item.bias)

    def set_progress(self, value: float) -> None:
        self.progress = min(1.0, max(0.0, float(value)))

    def _attention(self, node: Tensor, edge: Tensor, row: Tensor, col: Tensor):
        v2e_logits = self.v2e_score(node[row]).squeeze(-1)
        v2e = segment_softmax(v2e_logits.float(), col, edge.size(0)).to(node.dtype)
        edge = segment_sum(node[row] * v2e[:, None], col, edge.size(0))
        e2v_logits = self.e2v_out(
            self.e2v_dropout(F.gelu(self.e2v_norm(self.e2v_node(node[row]) + self.e2v_edge(edge[col]))))
        ).squeeze(-1)
        e2v = segment_softmax(e2v_logits.float(), row, node.size(0)).to(node.dtype)
        return edge, v2e, e2v

    def _regime(self, node: Tensor, edge: Tensor, row: Tensor, col: Tensor, risk: Tensor):
        one = node.new_ones(row.numel())
        edge_size = segment_sum(one, col, edge.size(0)).clamp_min(1)
        cosine = F.cosine_similarity(node[row], edge[col], dim=-1, eps=1e-8)
        dispersion = segment_sum((1 - cosine).clamp(0, 2), col, edge.size(0)) / edge_size
        edge_risk = segment_sum(risk, col, edge.size(0)) / edge_size
        size_pct = percentile(torch.log1p(edge_size), self.cfg.percentile_sample).to(node.dtype)
        features = torch.stack(
            (
                dispersion,
                edge_risk,
                size_pct,
                torch.log1p(edge_size) / torch.log1p(edge_size.max().clamp_min(1)),
            ),
            dim=-1,
        )
        prior = torch.sigmoid((self.cfg.regime_disp_tau - dispersion) / self.cfg.regime_disp_temp)
        learned = self.cfg.regime_learned_scale * torch.tanh(self.regime_head(features).squeeze(-1))
        return (prior + learned).clamp(0, 1), edge_risk

    def _cmr(
        self,
        raw_reliability: Tensor,
        dual_confidence: Tensor,
        row: Tensor,
        col: Tensor,
        num_nodes: int,
        num_edges: int,
    ):
        one = raw_reliability.new_ones(row.numel())
        edge_size = segment_sum(one, col, num_edges).clamp_min(1)
        node_degree = segment_sum(one, row, num_nodes).clamp_min(1)
        dual = self.cfg.dual_conf_floor + (1 - self.cfg.dual_conf_floor) * dual_confidence.detach().clamp(0, 1)
        base_suppression = (1 - raw_reliability).clamp(0, 1)
        rho = (1 - base_suppression * dual).clamp(self.cfg.cmr_floor, 1)
        local_badness = (1 - rho).clamp(0, 1)
        max_attenuation = max(1e-6, 1 - self.cfg.reliability_floor)
        action = (base_suppression / max_attenuation).clamp(0, 1)
        badness = torch.maximum(local_badness, (self.cfg.mass_action_scale * action * dual).clamp(0, 1))
        mean = segment_sum(badness, col, num_edges) / edge_size
        rms = torch.sqrt(segment_sum(badness.square(), col, num_edges) / edge_size + 1e-12)
        peak = badness.new_zeros(num_edges)
        peak.scatter_reduce_(0, col, badness, reduce="amax", include_self=True)
        mean_weight = 1 - self.cfg.mass_rms_weight - self.cfg.mass_peak_weight
        edge_badness = (mean_weight * mean + self.cfg.mass_rms_weight * rms + self.cfg.mass_peak_weight * peak).clamp(0, 1)
        edge_mass = (1 - self.cfg.edge_strength * edge_badness).clamp(self.cfg.edge_floor, 1)
        if self.cfg.node_preserve > 0:
            effective = segment_sum(rho, row, num_nodes).clamp_min(1e-12)
            scale = torch.maximum(torch.ones_like(effective), self.cfg.node_preserve * node_degree / effective)
            rho = (rho * scale[row]).clamp(self.cfg.cmr_floor, 1)
        return rho, edge_mass

    def forward(
        self, node: Tensor, index: Tensor, repair: bool, risk_mode: str = "learned", use_cmr: bool = True
    ) -> LayerOutput:
        row, col = index.long()
        num_nodes = node.size(0)
        num_edges = int(col.max().item()) + 1
        empty_edge = node.new_zeros((num_edges, node.size(1)))
        raw_edge, raw_v2e, raw_e2v = self._attention(node, empty_edge, row, col)
        raw_inc = self.edge_message(raw_edge[col]) * raw_e2v[:, None]
        raw_message = segment_sum(raw_inc, row, num_nodes)
        if not repair:
            updated = F.gelu(self.output_norm(node + F.dropout(raw_message, self.cfg.dropout, self.training)))
            return LayerOutput(updated, raw_edge, None)

        risk = self.ird(node, raw_edge, row, col, num_nodes, num_edges, risk_mode)
        q_edge, edge_risk = self._regime(node, raw_edge, row, col, risk.risk)
        risk_gate = torch.sigmoid((risk.risk - self.cfg.risk_tau) / self.cfg.risk_temp)
        action = (self.cfg.alpha_clean * self.progress * q_edge[col] * risk_gate).clamp(0, self.cfg.alpha_clean)
        raw_reliability = (1 - action * (1 - self.cfg.reliability_floor)).clamp(self.cfg.reliability_floor, 1)
        if use_cmr:
            reliability, edge_mass = self._cmr(
                raw_reliability, risk.dual_confidence, row, col, num_nodes, num_edges
            )
        else:
            reliability = raw_reliability
            edge_mass = raw_reliability.new_ones(num_edges)

        v2e = raw_v2e * reliability
        v2e = v2e / segment_sum(v2e, col, num_edges)[col].clamp_min(1e-12)
        clean_edge = segment_sum(node[row] * v2e[:, None], col, num_edges)
        e2v_logits = self.e2v_out(
            self.e2v_dropout(F.gelu(self.e2v_norm(self.e2v_node(node[row]) + self.e2v_edge(clean_edge[col]))))
        ).squeeze(-1)
        e2v = segment_softmax(e2v_logits.float(), row, num_nodes).to(node.dtype)
        e2v = e2v * reliability
        e2v = e2v / segment_sum(e2v, row, num_nodes)[row].clamp_min(1e-12)
        clean_inc = self.edge_message(clean_edge[col]) * e2v[:, None] * edge_mass[col, None]

        cosine = F.cosine_similarity(node[row], clean_edge[col], dim=-1, eps=1e-8)
        safe_weight = e2v.detach().clamp_min(0) * (1 - edge_risk[col]).clamp(0, 1) * torch.sigmoid(cosine / self.cfg.alt_temp)
        total_weight = segment_sum(safe_weight, row, num_nodes)
        excluded = (total_weight[row] - safe_weight).clamp_min(0)
        transport_conf = torch.sigmoid((excluded - self.cfg.conf_tau) / self.cfg.conf_temp)
        transport_conf = self.cfg.conf_floor + (1 - self.cfg.conf_floor) * transport_conf
        transport_conf = transport_conf * (excluded > 1e-12).to(transport_conf.dtype)

        # CMR only blends raw and cleaned messages; message transport is disabled.
        mixed_inc = (1 - action)[:, None] * raw_inc + action[:, None] * clean_inc
        message = segment_sum(mixed_inc, row, num_nodes)
        updated = F.gelu(self.output_norm(node + F.dropout(message, self.cfg.dropout, self.training)))
        degree = segment_sum(node.new_ones(row.numel()), row, num_nodes).clamp_min(1)
        risk.node_risk = segment_sum(risk.risk, row, num_nodes) / degree
        risk.node_dual_confidence = segment_sum(transport_conf, row, num_nodes) / degree
        risk.node_disagreement = segment_sum(
            (torch.sigmoid(risk.primal_logit) - torch.sigmoid(risk.dual_logit)).abs(),
            row,
            num_nodes,
        ) / degree
        return LayerOutput(updated, clean_edge, risk, transport_conf)
