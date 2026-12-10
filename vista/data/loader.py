from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch

from .types import HypergraphData


DATASETS = [
    "cora", "citeseer", "pubmed", "coauthor_cora", "coauthor_dblp",
    "20newsW100", "ModelNet40", "zoo", "NTU2012", "Mushroom",
    "yelp", "walmart-trips-100", "house-committees-100", "actor",
    "amazon", "pokec", "twitch", "german", "bail", "credit",
    "amazon_review", "magpm", "trivago", "ogbn_mag",
    # Existing converted citation datasets remain available.
    "cora_ml_cocitation", "dblp_citation_cocitation",
    "corafull_cocitation", "ogbn_arxiv_cocitation",
]

CORNELL = {"house-committees-100", "walmart-trips-100"}

# Datasets ship inside the package as vista/data/<name>/processed/data.pt.
DEFAULT_DATA_DIR = Path(__file__).resolve().parent


def _load(path: Path):
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    return payload[0] if isinstance(payload, tuple) else payload


def _value(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name)


def _scalar(value) -> int:
    return int(torch.as_tensor(value).view(-1)[0].item())


def _extract_v2e(edge_index: torch.Tensor, nodes: int, edges: int) -> torch.Tensor:
    index = torch.as_tensor(edge_index, dtype=torch.long).cpu()
    index = index[:, torch.argsort(index[0])]
    if int(index[0].max()) >= nodes:
        expected = nodes + edges - 1
        if int(index[0].max()) != expected:
            raise ValueError("num_hyperedges does not match the processed star graph")
        boundary = torch.where(index[0] == nodes)[0]
        if boundary.numel() == 0:
            raise ValueError("Cannot locate the V->E half of edge_index")
        index = index[:, : int(boundary.min())]
    index = index.clone()
    index[1] -= index[1].min()
    return index.contiguous()


def _structural_features(nodes: int, incidence: torch.Tensor, edges: int, dim: int = 100) -> torch.Tensor:
    row, col = incidence
    deg = torch.zeros(nodes).index_add_(0, row, torch.ones(row.numel()))
    size = torch.zeros(edges).index_add_(0, col, torch.ones(col.numel()))
    inc_size = size[col].clamp_min(1)
    mean = torch.zeros(nodes).index_add_(0, row, inc_size) / deg.clamp_min(1)
    minimum = torch.full((nodes,), float("inf"))
    maximum = torch.zeros(nodes)
    minimum.scatter_reduce_(0, row, inc_size, reduce="amin", include_self=True)
    maximum.scatter_reduce_(0, row, inc_size, reduce="amax", include_self=True)
    minimum = torch.where(torch.isfinite(minimum), minimum, torch.zeros_like(minimum))
    base = torch.stack((torch.log1p(deg), torch.log1p(mean), torch.log1p(minimum), torch.log1p(maximum)), 1)
    base = (base - base.mean(0, keepdim=True)) / base.std(0, keepdim=True).clamp_min(1e-6)
    if dim <= 4:
        return base[:, :dim]
    count = (dim - 4 + 1) // 2
    i = torch.arange(1, 5, dtype=torch.float32)[:, None]
    j = torch.arange(1, count + 1, dtype=torch.float32)[None, :]
    projection = base @ (torch.sin(0.731 * i * j) + torch.cos(0.417 * (i + 1) * j)) / 2
    return torch.cat((base, torch.sin(projection), torch.cos(projection)), 1)[:, :dim].contiguous()


def _hash(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        t = tensor.detach().cpu().contiguous()
        digest.update(str(t.dtype).encode())
        digest.update(str(tuple(t.shape)).encode())
        digest.update(t.numpy().tobytes())
    return digest.hexdigest()


def load_dataset(name: str, root: str | Path | None = None) -> HypergraphData:
    if name not in DATASETS:
        raise ValueError(f"Unsupported dataset: {name}")
    root = Path(root) if root is not None else DEFAULT_DATA_DIR
    # Accept <root>/<name>/processed (the layout shipped in this repository)
    # and <root>/pyg_data/hypergraph_dataset_updated/<name>/processed.
    folders = [
        root / name / "processed",
        root / "pyg_data" / "hypergraph_dataset_updated" / name / "processed",
    ]
    # Cornell datasets are commonly distributed as data_noise_0.6.pt, while
    # some local copies use data.pt. Accept both without requiring symlinks.
    files = ["data_noise_0.6.pt", "data.pt"] if name in CORNELL else ["data.pt", "data_noise_0.6.pt"]
    candidates = [folder / file for folder in folders for file in files]
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        expected = ", ".join(str(candidate) for candidate in candidates)
        raise FileNotFoundError(
            f"Missing processed dataset. Tried: {expected}. "
            f"Place the processed dataset under {root / name / 'processed'} "
            "or pass the correct directory with --data_dir."
        )
    obj = _load(path)
    x = torch.as_tensor(_value(obj, "x")).float().cpu().contiguous()
    y = torch.as_tensor(_value(obj, "y")).long().view(-1).cpu().contiguous()
    edge_index = torch.as_tensor(_value(obj, "edge_index")).long().cpu().contiguous()
    nodes = _scalar(obj.get("n_x", x.size(0)) if isinstance(obj, dict) else getattr(obj, "n_x", x.size(0)))
    edge_meta = obj.get("num_hyperedges") if isinstance(obj, dict) else getattr(obj, "num_hyperedges", None)
    edges = _scalar(edge_meta) if edge_meta is not None else int(edge_index[0].max()) - nodes + 1
    incidence = _extract_v2e(edge_index, nodes, edges)
    if name in CORNELL:
        y = y - y.min()
        x = _structural_features(nodes, incidence, int(incidence[1].max()) + 1, 100)
    if not torch.isfinite(x).all():
        raise ValueError(f"Non-finite features in {name}")
    data_hash = _hash(x, y, incidence)
    print(f"DATA {name}: nodes={nodes} features={x.size(1)} incidences={incidence.size(1)} hash={data_hash[:12]}")
    return HypergraphData(name, x, y, incidence, data_hash)
