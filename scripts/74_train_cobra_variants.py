"""Matched CoBRA-M3 baselines requested by the mock review.

Variants (all share the pool, folds, epoch rule, threshold rule and seeds):
  cobra_rnafm   RNA-FM input instead of RiNALMo (640-d)
  cobra_ss      RiNALMo plus predicted-secondary-structure node features (1282-d)
  cobra_focal   RiNALMo input with the focal plus triplet-centre objective of DUET
  cobra_narrow  RiNALMo input with a reduced hidden width (capacity control)

Results: results/review_training/baselines/<variant>/{cv,final}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

from duet_clean.cobra import attach_embeddings, train_one  # noqa: E402
from duet_clean.comparison import EXTERNAL_TESTS  # noqa: E402
from duet_clean.large_protocol import load_large_manifest  # noqa: E402
from duet_clean.large_results import (  # noqa: E402
    load_selected,
    output_path,
    save_standard_result,
    standardize_result,
)
from duet_clean.large_training import select_cv_hyperparameters  # noqa: E402

GRAPH = ROOT / "data" / "processed" / "graph_large_p80_cv5.pt"
DUAL = ROOT / "data" / "processed" / "dual_large_p80_cv5.pt"
TEST_SPLITS = ["TE18", "TL12", "JL10", "RB9"]
SEEDS = [42, 0, 1, 2, 3, 7, 11, 13, 17, 23]

VARIANTS = {
    "cobra_rnafm": {"asset": "graph", "in_dim": 640, "loss": "ce", "hidden": 64},
    "cobra_ss": {"asset": "dual", "in_dim": 1282, "loss": "ce", "hidden": 64},
    "cobra_focal": {"asset": "dual", "in_dim": 1280, "loss": "tcl_focal", "hidden": 64},
    "cobra_narrow": {"asset": "dual", "in_dim": 1280, "loss": "ce", "hidden": 16},
}


def load_asset(kind: str) -> dict:
    return torch.load(
        GRAPH if kind == "graph" else DUAL, map_location="cpu", weights_only=False
    )


def features(asset: dict, kind: str) -> dict[str, torch.Tensor]:
    output = {}
    for graphs in asset["graphs"].values():
        for graph in graphs:
            if kind == "graph":
                output[graph.rna_id] = graph.x.float()
                continue
            # RiNALMo occupies columns 640:1920 of the dual features
            output[graph.rna_id] = graph.x[:, 640:1920].float()
    return output


def ss_features(asset: dict) -> dict[str, torch.Tensor]:
    output = {}
    for graphs in asset["graphs"].values():
        for graph in graphs:
            length = graph.x.size(0)
            paired = torch.zeros(length, dtype=torch.float32)
            degree = torch.zeros(length, dtype=torch.float32)
            if hasattr(graph, "edge_type"):
                mask = graph.edge_type == 1
                if bool(mask.any()):
                    source = graph.edge_index[0, mask]
                    paired.index_fill_(0, source, 1.0)
                    degree.index_add_(0, source, torch.ones(int(mask.sum())))
            output[graph.rna_id] = torch.stack([paired, degree / 2.0], dim=1)
    return output


def build_embeddings(variant: str) -> dict[str, torch.Tensor]:
    spec = VARIANTS[variant]
    asset = load_asset(spec["asset"])
    base = features(asset, spec["asset"])
    if variant == "cobra_ss":
        paired = ss_features(asset)
        for rna_id in base:
            base[rna_id] = torch.cat([base[rna_id], paired[rna_id]], dim=1)
    return base


def splits_for(manifest: dict, fold: int | None):
    records, _ = load_large_manifest("large_p80_cv5")
    if fold is not None:
        fold_spec = manifest["folds"][fold]
        train_ids = set(fold_spec["training_ids"])
        val_ids = set(fold_spec["validation_ids"])
    else:
        train_ids = {record.rna_id for record in records["pool"]}
        val_ids = set()
    return {
        "train": [record for record in records["pool"] if record.rna_id in train_ids],
        "val": [record for record in records["pool"] if record.rna_id in val_ids],
        **{split: records[split] for split in EXTERNAL_TESTS},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--stage", choices=["cv", "select", "final"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--results-root", default="results/review_training/baselines")
    parser.add_argument("--checkpoint-root", default="checkpoints/review/baselines")
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    spec = VARIANTS[args.variant]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(
        (ROOT / "data" / "clean" / "manifests" / "large_p80_cv5.json").read_text(
            encoding="utf-8"
        )
    )
    embeddings = build_embeddings(args.variant)

    if args.stage == "select":
        base = ROOT / args.results_root / "cv" / args.variant
        paths = [base / f"seed42_fold{fold}.json" for fold in range(5)]
        missing = [str(path) for path in paths if not path.exists()]
        if missing:
            print(f"[wait] missing {len(missing)} folds", flush=True)
            return 1
        folds = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        selected = select_cv_hyperparameters(folds)
        selected.update(
            {
                "method": args.variant,
                "cv_seed": 42,
                "folds": [0, 1, 2, 3, 4],
                "fold_files": [str(path.relative_to(ROOT)) for path in paths],
            }
        )
        output = base / "selected.json"
        output.write_text(json.dumps(selected, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            f"[selected] {args.variant}: epoch={selected['selected_epoch']} "
            f"threshold={selected['threshold']:.3f}",
            flush=True,
        )
        return 0

    seeds = [42] if args.stage == "cv" else (args.seeds or SEEDS)
    jobs = (
        [(seed, fold) for seed in seeds for fold in range(5)]
        if args.stage == "cv"
        else [(seed, None) for seed in seeds]
    )
    selected = (
        load_selected(args.variant, args.results_root)
        if args.stage == "final"
        else None
    )
    checkpoint_dir = ROOT / args.checkpoint_root / args.variant
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for seed, fold in jobs:
        path = output_path(
            "cv" if fold is not None else "final",
            args.variant,
            seed,
            fold,
            results_root=args.results_root,
        )
        if path.exists():
            print(f"[skip] {path.relative_to(ROOT)}", flush=True)
            continue
        data = attach_embeddings(splits_for(manifest, fold), embeddings)
        fixed_epoch = int(selected["selected_epoch"]) if selected else None
        threshold = float(selected["threshold"]) if selected else None
        print(
            f"[{args.variant}] seed={seed} fold={fold} train={len(data['train'])} "
            f"val={len(data['val'])}",
            flush=True,
        )
        model, raw = train_one(
            data=data,
            test_splits=EXTERNAL_TESTS,
            seed=seed,
            protocol="controlled",
            device=device,
            epochs=args.epochs,
            batch_size=8,
            learning_rate=5e-4,
            weight_decay=1e-4,
            patience=12 if fold is not None else None,
            sample_weights=component_weights(manifest),
            fixed_epoch=fixed_epoch,
            threshold_override=threshold,
            in_dim=spec["in_dim"],
            hidden_dim=spec["hidden"],
            loss=spec["loss"],
        )
        checkpoint = checkpoint_dir / (
            f"seed{seed}_fold{fold}.pt" if fold is not None else f"seed{seed}.pt"
        )
        torch.save(
            {
                "state_dict": model.state_dict(),
                "seed": seed,
                "fold": fold,
                "threshold": raw["threshold"],
                "selected_epoch": raw["selected_epoch"],
            },
            checkpoint,
        )
        result = standardize_result(
            method=args.variant,
            seed=seed,
            threshold=float(raw["threshold"]),
            selected_epoch=int(raw["selected_epoch"]),
            per_chain={
                split: raw["per_chain"][split]
                for split in EXTERNAL_TESTS
                if split in raw["per_chain"]
            }
            | ({"val": raw["per_chain"]["val"]} if fold is not None else {}),
            fold=fold,
            fixed_epoch=fixed_epoch,
            validation_threshold_score=raw.get("validation_threshold_score"),
            oof_threshold=threshold,
        )
        result["checkpoint"] = str(checkpoint.relative_to(ROOT))
        save_standard_result(
            "cv" if fold is not None else "final",
            result,
            results_root=args.results_root,
        )
        print(
            f"  epoch={raw['selected_epoch']} threshold={raw['threshold']:.2f} "
            f"avg_MCC={sum(result['test'][s]['MCC'] for s in EXTERNAL_TESTS) / 4:.4f}",
            flush=True,
        )
    return 0


def component_weights(manifest: dict) -> dict[str, float]:
    weights = {}
    for cluster in manifest["clusters"]:
        size = int(cluster["cluster_size"])
        for rna_id in cluster["rna_ids"]:
            weights[rna_id] = 1.0 / size
    return weights


if __name__ == "__main__":
    raise SystemExit(main())
