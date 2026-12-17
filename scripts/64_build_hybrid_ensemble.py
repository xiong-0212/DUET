from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import matthews_corrcoef


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

from duet_clean.large_results import save_standard_result, standardize_result  # noqa: E402


METHOD = "duet_hybrid_struct"
SEEDS = [42, 0, 1, 2, 3, 7, 11, 13, 17, 23]
SPLITS = ["TE18", "TL12", "JL10"]
EXTERNAL_SPLITS = ["external_jiang", "time_dependent"]
MEMBERS = ["duet_ensemble", "grassp_rnafm", "grassp_ernie"]
RESULTS_ROOT = "results/nature_candidates"
MEMBER_ROOTS = {
    method: "results/large_protocol"
    for method in MEMBERS
}


def _logit(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(values / (1.0 - values))


def _sig(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _member_result(stage: str, method: str, fold: int | None, seed: int) -> dict:
    base = ROOT / MEMBER_ROOTS[method] / stage / method
    name = f"seed{seed}.json" if fold is None else f"seed{seed}_fold{fold}.json"
    return _load(base / name)


def _member_external(method: str, seed: int) -> dict:
    base = ROOT / MEMBER_ROOTS[method] / "external"
    return _load(base / f"{method}_seed{seed}.json")


def _merge_weighted(
    members: list[dict],
    weights: np.ndarray,
    split: str,
    threshold: float,
) -> dict:
    ids = sorted(members[0]["per_chain"][split])
    merged = {}
    for rna_id in ids:
        labels = np.asarray(
            members[0]["per_chain"][split][rna_id]["label"],
            dtype=int,
        )
        logits = []
        for member in members:
            payload = member["per_chain"][split][rna_id]
            if labels.tolist() != payload["label"]:
                raise ValueError(f"{split}/{rna_id}: label mismatch")
            logits.append(_logit(payload["prob"]))
        probability = _sig(np.average(np.stack(logits), axis=0, weights=weights))
        merged[rna_id] = {
            "label": labels.tolist(),
            "prob": probability.tolist(),
        }
    return merged


def _pooled_labels_probs(per_chain: dict) -> tuple[np.ndarray, np.ndarray]:
    ids = sorted(per_chain)
    labels = np.concatenate(
        [np.asarray(per_chain[rna_id]["label"], dtype=int) for rna_id in ids]
    )
    probabilities = np.concatenate(
        [np.asarray(per_chain[rna_id]["prob"], dtype=float) for rna_id in ids]
    )
    return labels, probabilities


def select_weights() -> dict:
    fold_labels = []
    fold_logits = []
    fold_epochs = []
    for fold in range(5):
        members = [_member_result("cv", method, fold, 42) for method in MEMBERS]
        ids = sorted(members[0]["per_chain"]["val"])
        fold_labels.append(
            np.concatenate(
                [
                    np.asarray(members[0]["per_chain"]["val"][rna_id]["label"], dtype=int)
                    for rna_id in ids
                ]
            )
        )
        fold_logits.append(
            np.stack(
                [
                    np.concatenate(
                        [
                            _logit(member["per_chain"]["val"][rna_id]["prob"])
                            for rna_id in ids
                        ]
                    )
                    for member in members
                ]
            )
        )
        fold_epochs.append(
            int(np.median([member["selected_epoch"] for member in members]))
        )

    best = None
    thresholds = np.linspace(0.05, 0.95, 91)
    for first in range(11):
        for second in range(11 - first):
            third = 10 - first - second
            weights = np.asarray([first, second, third], dtype=float) / 10.0
            probabilities = _sig(
                np.concatenate(
                    [
                        np.tensordot(weights, logits, axes=(0, 0))
                        for logits in fold_logits
                    ]
                )
            )
            labels = np.concatenate(fold_labels)
            for threshold in thresholds:
                score = matthews_corrcoef(labels, (probabilities >= threshold).astype(int))
                if best is None or score > best["oof_mcc"]:
                    best = {
                        "oof_mcc": float(score),
                        "threshold": float(threshold),
                        "weights": {
                            method: float(weight)
                            for method, weight in zip(MEMBERS, weights)
                        },
                        "selected_epoch": int(np.median(fold_epochs)),
                        "member_methods": MEMBERS,
                        "splits": SPLITS,
                    }
    return best


def build_cv(selected: dict) -> None:
    weights = np.asarray([selected["weights"][method] for method in MEMBERS])
    for fold in range(5):
        members = [_member_result("cv", method, fold, 42) for method in MEMBERS]
        result = {
            "method": METHOD,
            "seed": 42,
            "fold": fold,
            "threshold": float(selected["threshold"]),
            "selected_epoch": int(selected["selected_epoch"]),
            "per_chain": {
                "val": _merge_weighted(
                    members,
                    weights,
                    "val",
                    float(selected["threshold"]),
                )
            },
        }
        save_standard_result("cv", result, results_root=RESULTS_ROOT)


def build_final(selected: dict) -> None:
    weights = np.asarray([selected["weights"][method] for method in MEMBERS])
    for seed in SEEDS:
        members = [_member_result("final", method, None, seed) for method in MEMBERS]
        per_chain = {
            split: _merge_weighted(
                members,
                weights,
                split,
                float(selected["threshold"]),
            )
            for split in SPLITS
        }
        result = standardize_result(
            method=METHOD,
            seed=seed,
            threshold=float(selected["threshold"]),
            selected_epoch=0,
            per_chain=per_chain,
            test_splits=SPLITS,
            oof_threshold=float(selected["threshold"]),
        )
        result["member_methods"] = MEMBERS
        result["member_weights"] = selected["weights"]
        save_standard_result("final", result, results_root=RESULTS_ROOT)


def build_external(selected: dict) -> None:
    weights = np.asarray([selected["weights"][method] for method in MEMBERS])
    for seed in SEEDS:
        members = [_member_external(method, seed) for method in MEMBERS]
        per_chain = {
            split: _merge_weighted(
                members,
                weights,
                split,
                float(selected["threshold"]),
            )
            for split in EXTERNAL_SPLITS
        }
        result = standardize_result(
            method=METHOD,
            seed=seed,
            threshold=float(selected["threshold"]),
            selected_epoch=0,
            per_chain=per_chain,
            test_splits=EXTERNAL_SPLITS,
            oof_threshold=float(selected["threshold"]),
        )
        result["member_methods"] = MEMBERS
        result["member_weights"] = selected["weights"]
        path = (
            ROOT
            / RESULTS_ROOT
            / "external"
            / f"{METHOD}_seed{seed}.json"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["select", "cv", "final", "external"],
        required=True,
    )
    args = parser.parse_args()
    selected_path = ROOT / RESULTS_ROOT / "cv" / METHOD / "selected.json"
    if args.stage == "select":
        selected = select_weights()
        selected_path.parent.mkdir(parents=True, exist_ok=True)
        selected_path.write_text(
            json.dumps(selected, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(selected, indent=2, sort_keys=True))
        return 0
    selected = _load(selected_path)
    if args.stage == "cv":
        build_cv(selected)
    elif args.stage == "final":
        build_final(selected)
    else:
        build_external(selected)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
