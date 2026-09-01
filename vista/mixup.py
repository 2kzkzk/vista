from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class SupportQueryPairs:
    """Cached support-to-query pairs selected without query labels."""

    support_index: Tensor
    query_index: Tensor
    query_probability: Tensor
    query_quality: Tensor
    pair_similarity: Tensor
    candidate_count: int
    active_classes: int
    mean_similarity: float

    @property
    def pair_count(self) -> int:
        return int(self.support_index.numel())


@dataclass(frozen=True)
class MixupOutput:
    """Loss and diagnostics returned by risk-aware Support-Query Mixup."""

    loss: Tensor
    synthetic_count: int
    pair_count: int
    candidate_count: int
    active_classes: int
    mean_quality: float
    mean_lambda: float
    mean_similarity: float


def _empty_pairs(reference: Tensor, classes: int) -> SupportQueryPairs:
    device = reference.device
    return SupportQueryPairs(
        support_index=torch.empty(0, dtype=torch.long, device=device),
        query_index=torch.empty(0, dtype=torch.long, device=device),
        query_probability=torch.empty((0, classes), dtype=reference.dtype, device=device),
        query_quality=torch.empty(0, dtype=reference.dtype, device=device),
        pair_similarity=torch.empty(0, dtype=reference.dtype, device=device),
        candidate_count=0,
        active_classes=0,
        mean_similarity=0.0,
    )


def _zero_output(reference: Tensor, pairs: SupportQueryPairs | None = None) -> MixupOutput:
    return MixupOutput(
        loss=reference.sum() * 0.0,
        synthetic_count=0,
        pair_count=0 if pairs is None else pairs.pair_count,
        candidate_count=0 if pairs is None else pairs.candidate_count,
        active_classes=0 if pairs is None else pairs.active_classes,
        mean_quality=0.0,
        mean_lambda=0.0,
        mean_similarity=0.0 if pairs is None else pairs.mean_similarity,
    )


def _unique_greedy_assignment(similarities: Tensor) -> tuple[Tensor, Tensor]:
    """Assign distinct query candidates to supports when possible.

    This avoids repeatedly mixing every support with the same high-confidence
    query node, which otherwise produces very low synthetic diversity.
    """
    support_count, query_count = similarities.shape
    if support_count == 0 or query_count == 0:
        empty = torch.empty(0, dtype=torch.long, device=similarities.device)
        return empty, similarities.new_empty(0)

   
    if query_count < support_count:
        values, positions = similarities.max(dim=1)
        return positions, values

    flat_order = torch.argsort(similarities.flatten(), descending=True)
    assigned_support = torch.zeros(support_count, dtype=torch.bool, device=similarities.device)
    assigned_query = torch.zeros(query_count, dtype=torch.bool, device=similarities.device)
    positions = torch.full((support_count,), -1, dtype=torch.long, device=similarities.device)
    values = similarities.new_full((support_count,), -1.0)

    for flat in flat_order.tolist():
        support_id = flat // query_count
        query_id = flat % query_count
        if assigned_support[support_id] or assigned_query[query_id]:
            continue
        positions[support_id] = query_id
        values[support_id] = similarities[support_id, query_id]
        assigned_support[support_id] = True
        assigned_query[query_id] = True
        if bool(assigned_support.all()):
            break

   
    missing = positions < 0
    if bool(missing.any()):
        fallback_value, fallback_position = similarities[missing].max(dim=1)
        positions[missing] = fallback_position
        values[missing] = fallback_value
    return positions, values


@torch.no_grad()
def build_support_query_pairs(
    embeddings: Tensor,
    final_logits: Tensor,
    base_logits: Tensor,
    repair_logits: Tensor,
    node_risk: Tensor,
    labels: Tensor,
    train_mask: Tensor,
    *,
    query_per_class: int,
    confidence_threshold: float,
    require_agreement: bool,
    prototype_margin: float = 0.05,
    similarity_threshold: float = 0.20,
) -> SupportQueryPairs:
    """Select 
    """
    if embeddings.ndim != 2:
        raise ValueError("embeddings must have shape [num_nodes, hidden]")
    if final_logits.ndim != 2 or final_logits.size(0) != embeddings.size(0):
        raise ValueError("final_logits must have shape [num_nodes, classes]")
    if base_logits.shape != final_logits.shape or repair_logits.shape != final_logits.shape:
        raise ValueError("base, repaired, and final logits must have identical shapes")
    if node_risk.ndim != 1 or node_risk.numel() != embeddings.size(0):
        raise ValueError("node_risk must contain one value per node")
    if labels.ndim != 1 or labels.numel() != embeddings.size(0):
        raise ValueError("labels must contain one class index per node")
    if query_per_class < 1:
        raise ValueError("query_per_class must be at least 1")
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be in [0, 1]")
    if prototype_margin < 0:
        raise ValueError("prototype_margin must be non-negative")
    if not -1 <= similarity_threshold <= 1:
        raise ValueError("similarity_threshold must be in [-1, 1]")

    classes = final_logits.size(1)
    support_mask = train_mask.bool()
    target_mask = ~support_mask
    support_index_all = torch.where(support_mask)[0]
    if support_index_all.numel() == 0 or not bool(target_mask.any()):
        return _empty_pairs(embeddings, classes)
    support_labels = labels[support_index_all]

    probability = F.softmax(final_logits, dim=-1)
    confidence, pseudo_label = probability.max(dim=-1)
    base_prediction = base_logits.argmax(dim=-1)
    repair_prediction = repair_logits.argmax(dim=-1)

    normalized = F.normalize(embeddings.detach(), p=2, dim=-1)


    prototypes = []
    valid_prototype = []
    for class_id in range(classes):
        class_support = support_index_all[support_labels == class_id]
        if class_support.numel() == 0:
            prototypes.append(torch.zeros_like(normalized[0]))
            valid_prototype.append(False)
        else:
            prototype = F.normalize(normalized[class_support].mean(dim=0), p=2, dim=0)
            prototypes.append(prototype)
            valid_prototype.append(True)
    prototype_matrix = torch.stack(prototypes)
    prototype_similarity = normalized @ prototype_matrix.T
    invalid = torch.tensor(valid_prototype, device=embeddings.device).logical_not()
    if bool(invalid.any()):
        prototype_similarity[:, invalid] = -2.0

    top_values, top_classes = prototype_similarity.topk(k=min(2, classes), dim=-1)
    prototype_label = top_classes[:, 0]
    best_prototype_similarity = top_values[:, 0]
    if classes > 1:
        margin = top_values[:, 0] - top_values[:, 1]
    else:
        margin = torch.ones_like(best_prototype_similarity)

    eligible = target_mask & (confidence >= float(confidence_threshold))
    eligible &= prototype_label == pseudo_label
    eligible &= margin >= float(prototype_margin)
    if require_agreement:
        eligible &= (base_prediction == pseudo_label) & (repair_prediction == pseudo_label)

    
    clean = 1.0 - node_risk.detach().clamp(0.0, 1.0)
    affinity = ((best_prototype_similarity + 1.0) * 0.5).clamp(0.0, 1.0)
    margin_score = torch.sigmoid(10.0 * (margin - float(prototype_margin)))
    quality = (confidence * clean * affinity * margin_score).clamp_min(0.0)
    eligible &= quality > 0

    selected_candidates: list[Tensor] = []
    support_parts: list[Tensor] = []
    query_parts: list[Tensor] = []
    probability_parts: list[Tensor] = []
    quality_parts: list[Tensor] = []
    similarity_parts: list[Tensor] = []
    active_classes = 0

    for class_id in range(classes):
        class_candidates = torch.where(eligible & (pseudo_label == class_id))[0]
        if class_candidates.numel() == 0:
            continue

        class_support = support_index_all[support_labels == class_id]
        if class_support.numel() == 0:
            continue

        keep = min(int(query_per_class), int(class_candidates.numel()))
        ranking = torch.topk(quality[class_candidates], k=keep, largest=True).indices
        class_candidates = class_candidates[ranking]
        selected_candidates.append(class_candidates)

        similarities = normalized[class_support] @ normalized[class_candidates].T
        best_position, best_value = _unique_greedy_assignment(similarities)
        valid_pair = best_value >= float(similarity_threshold)
        if not bool(valid_pair.any()):
            continue

        class_support = class_support[valid_pair]
        best_position = best_position[valid_pair]
        best_value = best_value[valid_pair]
        paired_query = class_candidates[best_position]

        support_parts.append(class_support)
        query_parts.append(paired_query)
        probability_parts.append(probability[paired_query].detach())
       
        pair_affinity = ((best_value + 1.0) * 0.5).clamp(0.0, 1.0)
        quality_parts.append((quality[paired_query] * pair_affinity).detach())
        similarity_parts.append(best_value.detach())
        active_classes += 1

    candidate_count = int(torch.cat(selected_candidates).numel() if selected_candidates else 0)
    if not support_parts:
        empty = _empty_pairs(embeddings, classes)
        return SupportQueryPairs(
            support_index=empty.support_index,
            query_index=empty.query_index,
            query_probability=empty.query_probability,
            query_quality=empty.query_quality,
            pair_similarity=empty.pair_similarity,
            candidate_count=candidate_count,
            active_classes=0,
            mean_similarity=0.0,
        )

    similarities = torch.cat(similarity_parts)
    return SupportQueryPairs(
        support_index=torch.cat(support_parts),
        query_index=torch.cat(query_parts),
        query_probability=torch.cat(probability_parts),
        query_quality=torch.cat(quality_parts),
        pair_similarity=similarities,
        candidate_count=candidate_count,
        active_classes=active_classes,
        mean_similarity=float(similarities.mean().item()),
    )


def risk_aware_support_query_mixup_loss(
    embeddings: Tensor,
    labels: Tensor,
    classifier: nn.Module,
    pairs: SupportQueryPairs,
    *,
    lambda_min: float = 0.70,
    lambda_max: float = 0.90,
    multiplier: int = 1,
    dropout: float = 0.10,
    update_query: bool = False,
    adaptive_lambda: bool = True,
) -> MixupOutput:
    
    if not 0 <= lambda_min <= lambda_max <= 1:
        raise ValueError("lambda bounds must satisfy 0 <= min <= max <= 1")
    if multiplier < 1:
        raise ValueError("mixup multiplier must be at least 1")
    if not 0 <= dropout < 1:
        raise ValueError("mixup dropout must be in [0, 1)")
    if pairs.pair_count == 0:
        return _zero_output(embeddings, pairs)

    support = embeddings[pairs.support_index]
    query = embeddings[pairs.query_index]
    if not update_query:
        query = query.detach()

    support_label = labels[pairs.support_index].long()
    classes = pairs.query_probability.size(1)
    support_probability = F.one_hot(support_label, num_classes=classes).to(embeddings.dtype)
    query_probability = pairs.query_probability.detach().to(embeddings.dtype)
    quality = pairs.query_quality.detach().to(embeddings.dtype).clamp(0.0, 1.0)

    support = support.repeat_interleave(multiplier, dim=0)
    query = query.repeat_interleave(multiplier, dim=0)
    support_probability = support_probability.repeat_interleave(multiplier, dim=0)
    query_probability = query_probability.repeat_interleave(multiplier, dim=0)
    quality = quality.repeat_interleave(multiplier, dim=0)

    if adaptive_lambda:
        lam = float(lambda_max) - quality * float(lambda_max - lambda_min)
        
        jitter = torch.empty_like(lam).uniform_(-0.02, 0.02)
        lam = (lam + jitter).clamp(float(lambda_min), float(lambda_max))
    else:
        lam = torch.empty(support.size(0), device=support.device, dtype=support.dtype).uniform_(
            float(lambda_min), float(lambda_max)
        )

    mixed = lam[:, None] * support + (1.0 - lam[:, None]) * query
    soft_target = lam[:, None] * support_probability + (1.0 - lam[:, None]) * query_probability

    mixed = F.dropout(mixed, p=float(dropout), training=True)
    log_probability = F.log_softmax(classifier(mixed), dim=-1)
    per_sample = -(soft_target * log_probability).sum(dim=-1)
    
    sample_weight = quality.square().clamp_min(1e-8)
    loss = (per_sample * sample_weight).sum() / sample_weight.sum().clamp_min(1e-8)

    return MixupOutput(
        loss=loss,
        synthetic_count=int(mixed.size(0)),
        pair_count=pairs.pair_count,
        candidate_count=pairs.candidate_count,
        active_classes=pairs.active_classes,
        mean_quality=float(quality.mean().item()),
        mean_lambda=float(lam.mean().item()),
        mean_similarity=pairs.mean_similarity,
    )
