from __future__ import annotations

from dataclasses import dataclass
import torch


@dataclass
class HypergraphData:
    name: str
    x: torch.Tensor
    y: torch.Tensor
    incidence: torch.Tensor
    data_hash: str

    @property
    def num_features(self) -> int:
        return int(self.x.size(1))

    @property
    def num_classes(self) -> int:
        return int(torch.unique(self.y).numel())


class ModelData:
    def __init__(self, data: HypergraphData, device: torch.device | str):
        self.x = data.x.to(device)
        self.y = data.y.to(device)
        self.hyperedge_index = data.incidence.to(device)
