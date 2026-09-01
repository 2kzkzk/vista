from __future__ import annotations

import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from .data import ModelData, load_split
from .model import VISTA
from .model.config import config_for
from .mixup import (
    SupportQueryPairs,
    build_support_query_pairs,
    risk_aware_support_query_mixup_loss,
)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def _loss(log_prob, labels, smoothing: float):
    if smoothing <= 0:
        return F.nll_loss(log_prob, labels)
    nll = -log_prob.gather(1, labels[:, None]).squeeze(1)
    uniform = -log_prob.mean(1)
    return ((1 - smoothing) * nll + smoothing * uniform).mean()


@torch.no_grad()
def _accuracy(model, data, masks):
    model.eval()
    logits, _ = model(data)
    pred = logits.argmax(1)
    return {
        name: float((pred[mask] == data.y[mask]).float().mean())
        for name, mask in masks.items()
    }


@torch.no_grad()
def _final_metrics(model, data, masks):
    model.eval()
    logits, _ = model(data)
    pred = logits.argmax(1)
    result = {}
    for name, mask in masks.items():
        y = data.y[mask]
        p = pred[mask]
        result[f"{name}_acc"] = float((p == y).float().mean() * 100)
        result[f"{name}_macro_f1"] = 100 * float(
            f1_score(y.cpu(), p.cpu(), average="macro", zero_division=0)
        )
    return result


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {name}")
    if device.type == "cuda" and device.index is not None:
        if device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA device index {device.index} is unavailable; "
                f"found {torch.cuda.device_count()} CUDA device(s)"
            )
    return device


def run_seed(args, raw, seed: int):
    seed_all(seed)
    device = _device(args.device)
    data = ModelData(raw, device)
    masks = load_split(
        raw.y, raw.name, args.k, args.val, seed,
        args.split_dir, args.split_policy, raw.data_hash, device,
    )

    cfg = config_for(raw.name)
    model = VISTA(raw.num_features, raw.num_classes, cfg).to(device)
    model.reset_parameters()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val = -1.0
    best_epoch = 0
    best_state = None
    pair_cache: SupportQueryPairs | None = None
    mixup_refreshes = 0
    mixup_active_epochs = 0
    mixup_synthetic_total = 0
    mixup_pair_total = 0
    mixup_candidate_total = 0
    mixup_class_total = 0
    mixup_quality_total = 0.0
    mixup_lambda_total = 0.0
    mixup_similarity_total = 0.0
    started = time.time()

    for epoch in range(args.epochs):
        model.set_epoch(epoch)
        model.train()
        optimizer.zero_grad()
        logits, _ = model(data)
        log_prob = F.log_softmax(logits, 1)
        loss = _loss(log_prob[masks["train"]], data.y[masks["train"]], args.label_smoothing)
        loss = loss + model.auxiliary_loss(data.y, masks["train"])

        current = epoch + 1
        mixup_loss = logits.sum() * 0.0
        mixup_count = 0
        mixup_pairs = 0
        mixup_candidates = 0
        mixup_classes = 0
        mixup_quality = 0.0
        mixup_lambda = 0.0
        mixup_similarity = 0.0
        mixup_weight = 0.0

        if args.mixup and current >= args.mixup_start:
            refresh_due = (
                pair_cache is None
                or (current - args.mixup_start) % args.mixup_refresh == 0
            )
            if refresh_due:
                
                with torch.no_grad():
                    final_select = model.classifier(model.final_hidden.detach())
                    base_select = model.classifier(model.base_hidden.detach())
                    repair_select = model.classifier(model.repair_hidden.detach())
                    pair_cache = build_support_query_pairs(
                        model.final_hidden,
                        final_select,
                        base_select,
                        repair_select,
                        model.node_risk,
                        data.y,
                        masks["train"],
                        query_per_class=args.mixup_query_per_class,
                        confidence_threshold=args.mixup_confidence,
                        require_agreement=args.mixup_require_agreement,
                        prototype_margin=args.mixup_prototype_margin,
                        similarity_threshold=args.mixup_similarity_threshold,
                    )
                mixup_refreshes += 1

            ramp_progress = min(
                1.0,
                (current - args.mixup_start + 1) / max(1, args.mixup_ramp),
            )
            mixup_weight = args.mixup_weight * ramp_progress
            mixed = risk_aware_support_query_mixup_loss(
                model.final_hidden,
                data.y,
                model.classifier,
                pair_cache,
                lambda_min=args.mixup_lambda_min,
                lambda_max=args.mixup_lambda_max,
                multiplier=args.mixup_multiplier,
                dropout=args.mixup_dropout,
                update_query=args.mixup_update_query,
                adaptive_lambda=args.mixup_adaptive_lambda,
            )
            mixup_loss = mixed.loss
            mixup_count = mixed.synthetic_count
            mixup_pairs = mixed.pair_count
            mixup_candidates = mixed.candidate_count
            mixup_classes = mixed.active_classes
            mixup_quality = mixed.mean_quality
            mixup_lambda = mixed.mean_lambda
            mixup_similarity = mixed.mean_similarity

            if mixup_count > 0:
                mixup_active_epochs += 1
                mixup_synthetic_total += mixup_count
                mixup_pair_total += mixup_pairs
                mixup_candidate_total += mixup_candidates
                mixup_class_total += mixup_classes
                mixup_quality_total += mixup_quality
                mixup_lambda_total += mixup_lambda
                mixup_similarity_total += mixup_similarity
                loss = loss + mixup_weight * mixup_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if current % args.eval_step and current != args.epochs:
            continue
        scores = _accuracy(model, data, masks)
        if scores["valid"] > best_val:
            best_val = scores["valid"]
            best_epoch = current
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if current % args.print_every == 0 or current == args.epochs:
            print(
                f"seed={seed} epoch={current:03d} loss={loss.item():.4f} "
                f"mixup={mixup_loss.item():.4f}/{mixup_count} "
                f"w={mixup_weight:.4f} pairs={mixup_pairs} "
                f"candidates={mixup_candidates} classes={mixup_classes} "
                f"q={mixup_quality:.3f} lambda={mixup_lambda:.3f} "
                f"sim={mixup_similarity:.3f} "
                f"train={100*scores['train']:.2f} valid={100*scores['valid']:.2f}"
            )
        earliest_stop = args.early_start
        if args.mixup:
            earliest_stop = max(
                earliest_stop,
                args.mixup_start + args.mixup_min_active_epochs - 1,
            )
        if current >= earliest_stop and current - best_epoch >= args.patience:
            break

    if best_state is None:
        raise RuntimeError("No validation checkpoint was recorded")
    model.load_state_dict(best_state)
    result = _final_metrics(model, data, masks)
    denominator = max(1, mixup_active_epochs)
    result.update(
        seed=seed,
        best_epoch=best_epoch,
        train_time=time.time() - started,
        mixup_refreshes=mixup_refreshes,
        mixup_active_epochs=mixup_active_epochs,
        mixup_mean_synthetic=mixup_synthetic_total / denominator,
        mixup_mean_pairs=mixup_pair_total / denominator,
        mixup_mean_candidates=mixup_candidate_total / denominator,
        mixup_mean_active_classes=mixup_class_total / denominator,
        mixup_mean_quality=mixup_quality_total / denominator,
        mixup_mean_lambda=mixup_lambda_total / denominator,
        mixup_mean_similarity=mixup_similarity_total / denominator,
    )
    print(
        f"seed={seed} best={best_epoch} test_acc={result['test_acc']:.2f} "
        f"test_f1={result['test_macro_f1']:.2f}"
    )
    return result
