from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from .data import DATASETS, DEFAULT_DATA_DIR, load_dataset
from .train import run_seed


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _non_negative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return number


def _non_negative_float(value: str) -> float:
    number = float(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="VISTA",
        description="Few-shot hypergraph node classification with VISTA.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    evaluation = parser.add_argument_group("evaluation")
    evaluation.add_argument(
        "-d",
        "--data",
        "--dataset",
        dest="dataset",
        default="cora",
        choices=DATASETS + ["all"],
        help="dataset name; use 'all' to evaluate every supported dataset",
    )
    evaluation.add_argument(
        "-k",
        "--k",
        "--shot",
        "--shots",
        dest="k",
        type=_positive_int,
        default=5,
        metavar="K",
        help="number of labelled training nodes per class",
    )
    evaluation.add_argument(
        "--val",
        type=_positive_int,
        default=10,
        metavar="V",
        help="number of validation nodes per class",
    )
    evaluation.add_argument(
        "-r",
        "--run",
        "--runs",
        "--seeds",
        dest="seeds",
        type=_positive_int,
        default=5,
        metavar="N",
        help="number of independent random splits/runs",
    )
    evaluation.add_argument(
        "--seed_start",
        type=_non_negative_int,
        default=0,
        metavar="S",
        help="first random seed; N runs use seeds S to S+N-1",
    )
    evaluation.add_argument(
        "--device",
        default="auto",
        help="computation device, such as auto, cpu, cuda:0, or cuda:1",
    )
    evaluation.add_argument(
        "--data_dir",
        default=str(DEFAULT_DATA_DIR),
        help="root directory containing <dataset>/processed/data.pt; default: vista/data",
    )
    evaluation.add_argument(
        "--split_dir",
        default=argparse.SUPPRESS,
        help="split cache directory; default: <data_dir>/splits",
    )
    evaluation.add_argument(
        "--split_policy",
        default="auto",
        choices=["auto", "require", "regenerate"],
        help="auto: load or create; require: only load; regenerate: overwrite",
    )
    evaluation.add_argument(
        "--output",
        default="results",
        help="directory used to save CSV and JSON results",
    )
    evaluation.add_argument(
        "--tag",
        default="",
        help="optional result-file suffix for distinguishing experiment settings",
    )

    training = parser.add_argument_group("training")
    training.add_argument("--epochs", type=_positive_int, default=300, help="maximum number of training epochs")
    training.add_argument("--lr", type=float, default=0.005, help="Adam learning rate")
    training.add_argument("--weight_decay", type=_non_negative_float, default=0.001, help="Adam weight decay")
    training.add_argument(
        "--label_smoothing",
        type=_non_negative_float,
        default=0.05,
        help="classification label smoothing",
    )
    training.add_argument("--eval_step", type=_positive_int, default=10, help="evaluate validation accuracy every N epochs")
    training.add_argument("--print_every", type=_positive_int, default=20, help="print training status every N epochs")
    training.add_argument("--early_start", type=_positive_int, default=30, help="first epoch at which early stopping is allowed")
    training.add_argument("--patience", type=_positive_int, default=30, help="early-stopping patience measured in epochs")

    mixup = parser.add_argument_group("Risk-aware Support-Query Mixup")
    mixup.add_argument(
        "--mixup",
        action="store_true",
        help="enable risk-aware support-query Mixup",
    )
    mixup.add_argument(
        "--mixup_multiplier",
        type=_positive_int,
        default=1,
        help="synthetic samples generated per valid support-query pair",
    )
    mixup.add_argument(
        "--mixup_weight",
        type=_non_negative_float,
        default=0.02,
        help="maximum Mixup loss weight after ramp-up",
    )
    mixup.add_argument(
        "--mixup_start",
        type=_positive_int,
        default=50,
        help="1-based epoch at which Mixup ramp-up begins",
    )
    mixup.add_argument(
        "--mixup_ramp",
        type=_positive_int,
        default=30,
        help="epochs used to increase Mixup weight from zero to its maximum",
    )
    mixup.add_argument(
        "--mixup_query_per_class",
        type=_positive_int,
        default=argparse.SUPPRESS,
        metavar="Q",
        help="top-Q unlabeled candidates retained per predicted class; default: K",
    )
    mixup.add_argument(
        "--mixup_confidence",
        type=float,
        default=0.9,
        help="minimum final-prediction confidence for an unlabeled candidate",
    )
    mixup.add_argument(
        "--mixup_lambda_min",
        type=float,
        default=0.70,
        help="minimum labelled-support contribution in each mixed embedding",
    )
    mixup.add_argument(
        "--mixup_lambda_max",
        type=float,
        default=0.90,
        help="maximum labelled-support contribution in each mixed embedding",
    )
    mixup.add_argument(
        "--mixup_refresh",
        type=_positive_int,
        default=10,
        help="epochs between support-query candidate refreshes",
    )
    mixup.add_argument(
        "--mixup_require_agreement",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="require Base, Repaired, and Final predictions to agree",
    )
    mixup.add_argument(
        "--mixup_update_query",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="whether Mixup gradients update selected unlabeled query embeddings",
    )
    mixup.add_argument(
        "--mixup_prototype_margin",
        type=_non_negative_float,
        default=0.05,
        help="minimum cosine-margin between the predicted support prototype and the runner-up",
    )
    mixup.add_argument(
        "--mixup_similarity_threshold",
        type=float,
        default=0.20,
        help="minimum cosine similarity between a support and its paired query",
    )
    mixup.add_argument(
        "--mixup_dropout",
        type=_non_negative_float,
        default=0.10,
        help="dropout applied only to synthetic mixed embeddings",
    )
    mixup.add_argument(
        "--mixup_min_active_epochs",
        type=_non_negative_int,
        default=30,
        help="minimum Mixup-active epochs before early stopping is allowed",
    )
    mixup.add_argument(
        "--mixup_adaptive_lambda",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="adapt query contribution to pair reliability",
    )
    return parser


def _save(args, dataset: str, rows) -> None:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    mode = "mixup" if args.mixup else "full"
    suffix = f"_{args.tag}" if args.tag else ""
    tag = f"{dataset}_{mode}_k{args.k}_val{args.val}{suffix}"

    with (out / f"{tag}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for key in ("test_acc", "test_macro_f1"):
        values = np.asarray([row[key] for row in rows])
        summary[key] = {"mean": float(values.mean()), "std": float(values.std())}

    payload = {
        "configuration": {
            "dataset": dataset,
            "shot": args.k,
            "validation_per_class": args.val,
            "runs": args.seeds,
            "seed_start": args.seed_start,
            "split_policy": args.split_policy,
            "training": {
                "epochs": args.epochs,
                "learning_rate": args.lr,
                "weight_decay": args.weight_decay,
                "label_smoothing": args.label_smoothing,
            },
            "mixup": {
                "enabled": bool(args.mixup),
                "strategy": "risk_aware_support_query",
                "multiplier": args.mixup_multiplier,
                "maximum_weight": args.mixup_weight,
                "start_epoch": args.mixup_start,
                "ramp_epochs": args.mixup_ramp,
                "query_per_class": args.mixup_query_per_class,
                "confidence_threshold": args.mixup_confidence,
                "lambda_min": args.mixup_lambda_min,
                "lambda_max": args.mixup_lambda_max,
                "refresh_epochs": args.mixup_refresh,
                "require_agreement": bool(args.mixup_require_agreement),
                "update_query": bool(args.mixup_update_query),
                "prototype_margin": args.mixup_prototype_margin,
                "similarity_threshold": args.mixup_similarity_threshold,
                "synthetic_dropout": args.mixup_dropout,
                "minimum_active_epochs": args.mixup_min_active_epochs,
                "adaptive_lambda": bool(args.mixup_adaptive_lambda),
            },
        },
        "summary": summary,
        "seeds": rows,
    }
    (out / f"{tag}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"{dataset}: Acc={summary['test_acc']['mean']:.2f}±{summary['test_acc']['std']:.2f}, "
        f"F1={summary['test_macro_f1']['mean']:.2f}±{summary['test_macro_f1']['std']:.2f}"
    )


def _validate_args(args) -> None:
    if args.lr <= 0:
        raise SystemExit("--lr must be positive")
    if not 0 <= args.label_smoothing < 1:
        raise SystemExit("--label_smoothing must be in [0, 1)")
    if not 0 <= args.mixup_confidence <= 1:
        raise SystemExit("--mixup_confidence must be in [0, 1]")
    if not 0 <= args.mixup_lambda_min <= args.mixup_lambda_max <= 1:
        raise SystemExit(
            "Mixup lambda bounds must satisfy 0 <= --mixup_lambda_min "
            "<= --mixup_lambda_max <= 1"
        )
    if not -1 <= args.mixup_similarity_threshold <= 1:
        raise SystemExit("--mixup_similarity_threshold must be in [-1, 1]")
    if not 0 <= args.mixup_dropout < 1:
        raise SystemExit("--mixup_dropout must be in [0, 1)")
    if args.tag and not re.fullmatch(r"[A-Za-z0-9._-]+", args.tag):
        raise SystemExit("--tag may contain only letters, numbers, '.', '_', and '-'")


def main() -> None:
    args = _parser().parse_args()
    if not hasattr(args, "mixup_query_per_class"):
        args.mixup_query_per_class = 2 * args.k
    if not hasattr(args, "split_dir"):
        args.split_dir = str(Path(args.data_dir) / "splits")
    _validate_args(args)

    datasets = DATASETS if args.dataset == "all" else [args.dataset]
    print(
        "RUN "
        f"dataset={args.dataset} shot={args.k} val={args.val} runs={args.seeds} "
        f"seeds={args.seed_start}-{args.seed_start + args.seeds - 1} "
        f"device={args.device} split_policy={args.split_policy}"
    )
    if args.mixup:
        print(
            "MIXUP "
            "strategy=risk_aware_support_query "
            f"multiplier={args.mixup_multiplier} "
            f"max_weight={args.mixup_weight} start={args.mixup_start} "
            f"ramp={args.mixup_ramp} query_per_class={args.mixup_query_per_class} "
            f"confidence={args.mixup_confidence} "
            f"lambda=[{args.mixup_lambda_min},{args.mixup_lambda_max}] "
            f"refresh={args.mixup_refresh} "
            f"agreement={args.mixup_require_agreement} "
            f"update_query={args.mixup_update_query} "
            f"prototype_margin={args.mixup_prototype_margin} "
            f"similarity_threshold={args.mixup_similarity_threshold} "
            f"synthetic_dropout={args.mixup_dropout} "
            f"min_active_epochs={args.mixup_min_active_epochs} "
            f"adaptive_lambda={args.mixup_adaptive_lambda} "
            f"label_smoothing={args.label_smoothing}"
        )

    failures = []
    for name in datasets:
        try:
            data = load_dataset(name, args.data_dir)
            rows = [
                run_seed(args, data, seed)
                for seed in range(args.seed_start, args.seed_start + args.seeds)
            ]
            _save(args, name, rows)
        except Exception as error:
            failures.append((name, str(error)))
            print(f"[FAILED] {name}: {error}")
            if args.dataset != "all":
                raise

    if failures:
        raise SystemExit("; ".join(f"{name}: {error}" for name, error in failures))
