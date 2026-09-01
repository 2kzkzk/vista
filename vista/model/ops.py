from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple

import torch
from torch import Tensor


def segment_sum(src: Tensor, index: Tensor, size: int) -> Tensor:
    out = src.new_zeros((size,) + tuple(src.shape[1:]))
    if index.numel():
        out.index_add_(0, index, src)
    return out


def segment_softmax(values: Tensor, index: Tensor, size: int) -> Tensor:
    maximum = values.new_full((size,), -torch.inf)
    maximum.scatter_reduce_(0, index, values, reduce="amax", include_self=True)
    exp = torch.exp(values - maximum[index])
    return exp / segment_sum(exp, index, size)[index].clamp_min(1e-12)


def chunks(length: int, size: int) -> Iterable[Tuple[int, int]]:
    for start in range(0, length, size):
        yield start, min(start + size, length)


def percentile(x: Tensor, sample_size: int, bins: int = 32) -> Tensor:
    if x.numel() == 0:
        return x
    z = x.detach().float()
    finite = torch.isfinite(z)
    if not bool(finite.any()):
        return torch.zeros_like(x)
    sample = z[finite]
    if sample.numel() > sample_size:
        step = max(1, sample.numel() // sample_size)
        sample = sample[::step][:sample_size]
    if sample.numel() < 2 or float((sample.max() - sample.min()).abs()) <= 1e-12:
        return torch.full_like(x, 0.5)
    q = torch.linspace(0, 1, bins + 1, device=x.device)
    boundaries = torch.quantile(sample, q)[1:-1].contiguous()
    rank = torch.bucketize(z, boundaries).to(x.dtype) / float(bins)
    return torch.where(finite, rank, torch.full_like(rank, 0.5))


@dataclass
class RiskOutput:
    risk_logit: Tensor
    risk: Tensor
    primal_logit: Tensor
    dual_logit: Tensor
    primal_available: Tensor
    dual_available: Tensor
    dual_confidence: Tensor
    node_risk: Tensor
    node_dual_confidence: Tensor
    node_disagreement: Tensor


@dataclass
class LayerOutput:
    node: Tensor
    edge: Tensor
    risk: RiskOutput | None
    transport_confidence: Tensor | None = None
