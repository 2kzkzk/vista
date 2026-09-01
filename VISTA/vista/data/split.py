from __future__ import annotations

import hashlib
import os
from pathlib import Path

import torch


POLICIES = {"auto", "require", "regenerate"}


class SplitMismatchError(ValueError):
    """Raised when a cached split is incompatible with the requested split."""


def _hash(labels: torch.Tensor) -> str:
    return hashlib.sha256(labels.cpu().contiguous().numpy().tobytes()).hexdigest()


def _validate(labels, masks, k, v) -> None:
    required_keys = {"train", "valid", "test"}
    if set(masks) != required_keys:
        raise SplitMismatchError(
            f"Split masks must contain exactly {sorted(required_keys)}, "
            f"but found {sorted(masks)}"
        )

    for name, mask in masks.items():
        if mask.numel() != labels.numel():
            raise SplitMismatchError(
                f"Split mask '{name}' has {mask.numel()} entries, "
                f"but the dataset has {labels.numel()} nodes"
            )

    if bool(
        (masks["train"] & masks["valid"]).any()
        or (masks["train"] & masks["test"]).any()
        or (masks["valid"] & masks["test"]).any()
    ):
        raise SplitMismatchError("Split masks overlap")
    if not bool((masks["train"] | masks["valid"] | masks["test"]).all()):
        raise SplitMismatchError("Split does not cover all nodes")

    for cls in torch.unique(labels):
        current = labels == cls
        if int((masks["train"] & current).sum()) != k:
            raise SplitMismatchError(f"Invalid training split for class {int(cls)}")
        if int((masks["valid"] & current).sum()) != v:
            raise SplitMismatchError(f"Invalid validation split for class {int(cls)}")
        if int((masks["test"] & current).sum()) < 1:
            raise SplitMismatchError(f"Class {int(cls)} has no test node")


def generate(labels: torch.Tensor, k: int, v: int, seed: int):
    labels = labels.cpu().long().view(-1)
    masks = {
        name: torch.zeros(labels.numel(), dtype=torch.bool)
        for name in ("train", "valid", "test")
    }
    generator = torch.Generator().manual_seed(seed)

    for cls in torch.unique(labels, sorted=True):
        index = torch.where(labels == cls)[0]
        required = k + v + 1
        if index.numel() < required:
            raise ValueError(
                f"Class {int(cls)} has only {index.numel()} nodes, "
                f"but at least {required} are required for k={k}, val={v}"
            )
        index = index[torch.randperm(index.numel(), generator=generator)]
        masks["train"][index[:k]] = True
        masks["valid"][index[k : k + v]] = True
        masks["test"][index[k + v :]] = True

    _validate(labels, masks, k, v)
    return masks


def _load_cached(
    path: Path, labels, dataset, k, v, seed, data_hash, *, strict_data_hash: bool
):
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        masks = {name: value.bool() for name, value in payload["masks"].items()}
    except (EOFError, KeyError, RuntimeError, TypeError) as exc:
        raise SplitMismatchError(f"Invalid cached split file: {path}") from exc

    metadata = payload.get("metadata", {})
    expected = {
        "dataset": dataset,
        "seed": seed,
        "train_per_class": k,
        "valid_per_class": v,
        "label_hash": _hash(labels),
    }
    mismatched = [
        key for key, value in expected.items()
        if metadata.get(key) != value
    ]
    if mismatched:
        fields = ", ".join(mismatched)
        raise SplitMismatchError(
            f"Cached split does not match the current run ({fields}): {path}"
        )

    # A split is generated only from the ordered label vector, k, v, and seed.
    # Feature or incidence preprocessing may change the full data hash without
    # changing the validity of the node-index split. Keep the hash for auditing,
    # but do not reject an otherwise compatible split because of it.
    cached_data_hash = metadata.get("data_hash")
    if data_hash and cached_data_hash != data_hash:
        if strict_data_hash:
            raise SplitMismatchError(
                f"Cached split does not match the current run (data_hash): {path}"
            )
        print(
            "SPLIT warning: data_hash changed, but labels and split settings "
            f"match; reusing {path}"
        )

    _validate(labels, masks, k, v)
    return masks


def _save_split(path, masks, dataset, labels, k, v, seed, data_hash):
    metadata = {
        "dataset": dataset,
        "seed": seed,
        "train_per_class": k,
        "valid_per_class": v,
        "label_hash": _hash(labels),
        "data_hash": data_hash,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".tmp.{os.getpid()}")
    torch.save({"masks": masks, "metadata": metadata}, temporary)
    os.replace(temporary, path)


def load_split(
    labels,
    dataset,
    k,
    v,
    seed,
    root="data/splits",
    policy="auto",
    data_hash="",
    device="cpu",
):
    if policy not in POLICIES:
        raise ValueError(f"Unsupported split policy: {policy}")

    labels = labels.cpu().long().view(-1)
    path = Path(root) / f"k{k}_v{v}" / dataset / f"split_seed{seed}.pt"

    if path.exists() and policy != "regenerate":
        try:
            masks = _load_cached(
                path,
                labels,
                dataset,
                k,
                v,
                seed,
                data_hash,
                strict_data_hash=(policy == "require"),
            )
            print(f"SPLIT load: dataset={dataset} seed={seed} path={path}")
            return {name: mask.to(device) for name, mask in masks.items()}
        except SplitMismatchError as exc:
            if policy == "require":
                raise ValueError(
                    f"{exc}. Use --split_policy regenerate to replace it."
                ) from exc
            print(f"SPLIT stale: {exc}; regenerating automatically")

    elif policy == "require":
        raise FileNotFoundError(
            f"Required split not found: {path}. "
            "Run with --split_policy auto to generate it."
        )

    masks = generate(labels, k, v, seed)
    _save_split(path, masks, dataset, labels, k, v, seed, data_hash)
    action = "regenerate" if policy == "regenerate" else "generate"
    print(f"SPLIT {action}: dataset={dataset} seed={seed} path={path}")

    return {name: mask.to(device) for name, mask in masks.items()}
