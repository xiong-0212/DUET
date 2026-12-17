"""Within-chain label-permutation null and label-ambiguity ceiling.

Two analyses that the previous revision did not report.

1. Permutation null.  Every comparison in the manuscript is relative to another
   model.  This script asks whether the absolute level of the test-clean MCC is
   distinguishable from chance given the class imbalance and the chain structure.
   Labels are permuted inside each test chain, which preserves the per-chain
   positive count, the chain lengths and the prediction vectors, and destroys only
   the residue-position correspondence.  Because the predictions are spatially
   autocorrelated, this null is wider than an independent-residue null and is
   therefore conservative.

2. Label-ambiguity ceiling.  The sequence-identical audit lists groups of records
   with identical input and non-identical targets.  A ligand-agnostic sequence-only
   model can at best return the modal label of such a group, so the modal-label
   predictor evaluated on every record of every group is an empirical upper bound
   on what this input can support.

Usage:
    conda activate xxx && python -u scripts/67_signal_null.py
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEEDS = [42, 0, 1, 2, 3, 7, 11, 13, 17, 23]
SPLITS = ["TE18", "TL12", "JL10", "RB9"]
METHODS = ["cobra", "duet_graph", "duet_tcn", "duet_dense", "duet_ensemble"]
N_PERMUTATIONS = 1000
PERMUTATION_SEED = 20261211


def load_run(method: str, seed: int) -> dict[str, Any]:
    path = ROOT / "results" / "large_protocol" / "final" / method / f"seed{seed}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(1, len(values) + 1, dtype=float)
    sorted_values = values[order]
    start = 0
    for index in range(1, len(sorted_values) + 1):
        if index == len(sorted_values) or sorted_values[index] != sorted_values[start]:
            if index - start > 1:
                ranks[order[start:index]] = ranks[order[start:index]].mean()
            start = index
    return ranks


def mcc_from_counts(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray, tn: np.ndarray) -> np.ndarray:
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    numerator = tp * tn - fp * fn
    output = np.zeros_like(numerator, dtype=float)
    np.divide(numerator, denominator, out=output, where=denominator > 0)
    return output


def auc_from_rank_sum(
    positive_rank_sum: np.ndarray,
    n_positive: np.ndarray,
    n_negative: np.ndarray,
) -> np.ndarray:
    numerator = positive_rank_sum - n_positive * (n_positive + 1) / 2.0
    denominator = n_positive * n_negative
    output = np.full(numerator.shape, 0.5, dtype=float)
    np.divide(numerator, denominator, out=output, where=denominator > 0)
    return output


def chain_arrays(
    run: dict[str, Any],
    split: str,
) -> tuple[list[str], list[np.ndarray], list[np.ndarray]]:
    payload = run["per_chain"][split]
    chain_ids = sorted(payload)
    labels = [np.asarray(payload[key]["label"], dtype=np.int8) for key in chain_ids]
    probs = [np.asarray(payload[key]["prob"], dtype=float) for key in chain_ids]
    return chain_ids, labels, probs


def permutation_null(labels: list[np.ndarray], probs: list[np.ndarray], threshold: float) -> dict[str, Any]:
    lengths = np.asarray([len(value) for value in labels], dtype=int)
    total = int(lengths.sum())
    y = np.concatenate(labels).astype(np.int8)
    p = np.concatenate(probs)
    predicted = (p >= threshold).astype(np.float32)
    ranks = average_ranks(p)

    observed_tp = float(predicted @ y)
    observed_positive = float(y.sum())
    observed_predicted = float(predicted.sum())
    observed_mcc = float(
        mcc_from_counts(
            np.asarray([observed_tp]),
            np.asarray([observed_predicted - observed_tp]),
            np.asarray([observed_positive - observed_tp]),
            np.asarray([total - observed_predicted - (observed_positive - observed_tp)]),
        )[0]
    )
    observed_auc = float(
        auc_from_rank_sum(
            np.asarray([ranks @ y]),
            np.asarray([observed_positive]),
            np.asarray([total - observed_positive]),
        )[0]
    )

    rng = np.random.default_rng(PERMUTATION_SEED)
    permuted_labels = np.empty((N_PERMUTATIONS, total), dtype=np.float32)
    offset = 0
    for length in lengths:
        block = slice(offset, offset + length)
        source = y[block]
        indices = np.argsort(
            rng.random((N_PERMUTATIONS, length)),
            axis=1,
            kind="mergesort",
        )
        permuted_labels[:, block] = source[indices]
        offset += length

    strategies = permuted_labels.sum(axis=1).astype(float)
    positive_rank_sum = permuted_labels @ ranks.astype(np.float32)

    tp = permuted_labels @ predicted
    fp = observed_predicted - tp
    fn = strategies - tp
    tn = total - observed_predicted - fn
    mcc = mcc_from_counts(tp.astype(float), fp.astype(float), fn.astype(float), tn.astype(float))
    auc = auc_from_rank_sum(
        positive_rank_sum.astype(float),
        strategies,
        total - strategies,
    )

    def summarise(null: np.ndarray, observed: float) -> dict[str, Any]:
        exceed = int((null >= observed).sum())
        return {
            "observed": observed,
            "null_mean": float(null.mean()),
            "null_sd": float(null.std(ddof=1)),
            "null_q95": float(np.quantile(null, 0.95)),
            "null_q99": float(np.quantile(null, 0.99)),
            "null_max": float(null.max()),
            "z_score": float((observed - null.mean()) / null.std(ddof=1)) if null.std(ddof=1) > 0 else None,
            "empirical_p": float((exceed + 1) / (N_PERMUTATIONS + 1)),
            "n_null_at_or_above": exceed,
        }

    return {
        "n_residues": total,
        "n_positive": int(observed_positive),
        "n_predicted": int(observed_predicted),
        "threshold": float(threshold),
        "mcc": summarise(mcc, observed_mcc),
        "auc": summarise(auc, observed_auc),
    }


def duplicate_ceiling() -> dict[str, Any]:
    groups = json.loads(
        (ROOT / "results" / "exact_duplicate_groups.json").read_text(encoding="utf-8")
    )["raw"]
    manifest = json.loads(
        (ROOT / "data" / "clean" / "manifests" / "large_p80_cv5.json").read_text(
            encoding="utf-8"
        )
    )
    labels = {
        record["rna_id"]: record["labels"]
        for values in manifest["splits"].values()
        for record in values
    }

    tp = tn = fp = fn = 0
    total_positions = 0
    conflicting_positions = 0
    record_positions = 0
    jaccard_values: list[float] = []
    used_groups = 0
    for group in groups:
        members = [record["rna_id"] for record in group["records"] if record["rna_id"] in labels]
        if len(members) < 2:
            continue
        used_groups += 1
        length = group["length"]
        matrix = np.asarray(
            [np.frombuffer(labels[key][:length].encode(), dtype=np.uint8) - 48 for key in members],
            dtype=np.int8,
        )
        modal = (matrix.sum(axis=0) * 2 >= len(members)).astype(np.int8)
        total_positions += length
        conflicting_positions += int((matrix != modal[None, :]).any(axis=0).sum())
        record_positions += int(matrix.size)
        tp += int(((modal == 1) & (matrix == 1)).sum())
        tn += int(((modal == 0) & (matrix == 0)).sum())
        fp += int(((modal == 1) & (matrix == 0)).sum())
        fn += int(((modal == 0) & (matrix == 1)).sum())
        for first, second in itertools.combinations(range(len(members)), 2):
            left, right = matrix[first], matrix[second]
            union = int(((left | right) == 1).sum())
            if union:
                jaccard_values.append(int((left & right).sum()) / union)

    accuracy = (tp + tn) / record_positions if record_positions else 0.0
    return {
        "n_groups": used_groups,
        "n_positions": total_positions,
        "n_record_positions": record_positions,
        "conflicting_positions": conflicting_positions,
        "conflicting_fraction": conflicting_positions / total_positions if total_positions else 0.0,
        "mean_pairwise_jaccard": float(np.mean(jaccard_values)) if jaccard_values else None,
        "modal_prediction": {
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "accuracy": accuracy,
            "mcc": float(
                mcc_from_counts(
                    np.asarray([float(tp)]),
                    np.asarray([float(fp)]),
                    np.asarray([float(fn)]),
                    np.asarray([float(tn)]),
                )[0]
            ),
        },
    }


def main() -> int:
    report: dict[str, Any] = {
        "protocol": {
            "seeds": SEEDS,
            "splits": SPLITS,
            "methods": METHODS,
            "n_permutations": N_PERMUTATIONS,
            "permutation_seed": PERMUTATION_SEED,
            "permutation_scheme": "labels permuted within each test chain",
            "metrics": ["mcc_at_selected_threshold", "auc"],
            "results_root": "results/large_protocol/final",
        },
        "permutation_null": {},
        "duplicate_ceiling": duplicate_ceiling(),
    }

    for method in METHODS:
        runs = [load_run(method, seed) for seed in SEEDS]
        method_block: dict[str, Any] = {}
        for split in SPLITS + ["all"]:
            mcc_observed: list[float] = []
            auc_observed: list[float] = []
            mcc_z: list[float] = []
            auc_z: list[float] = []
            mcc_p: list[float] = []
            auc_p: list[float] = []
            null_mcc_mean: list[float] = []
            null_mcc_sd: list[float] = []
            null_mcc_q95: list[float] = []
            null_auc_mean: list[float] = []
            null_auc_sd: list[float] = []
            n_residues = 0
            for run in runs:
                if split == "all":
                    labels: list[np.ndarray] = []
                    probs: list[np.ndarray] = []
                    for name in SPLITS:
                        _, split_labels, split_probs = chain_arrays(run, name)
                        labels.extend(split_labels)
                        probs.extend(split_probs)
                else:
                    _, labels, probs = chain_arrays(run, split)
                result = permutation_null(labels, probs, float(run["threshold"]))
                mcc_observed.append(result["mcc"]["observed"])
                auc_observed.append(result["auc"]["observed"])
                mcc_z.append(result["mcc"]["z_score"])
                auc_z.append(result["auc"]["z_score"])
                mcc_p.append(result["mcc"]["empirical_p"])
                auc_p.append(result["auc"]["empirical_p"])
                null_mcc_mean.append(result["mcc"]["null_mean"])
                null_mcc_sd.append(result["mcc"]["null_sd"])
                null_mcc_q95.append(result["mcc"]["null_q95"])
                null_auc_mean.append(result["auc"]["null_mean"])
                null_auc_sd.append(result["auc"]["null_sd"])
                n_residues = result["n_residues"]
            method_block[split] = {
                "n_residues": n_residues,
                "observed_mcc_mean": float(np.mean(mcc_observed)),
                "observed_mcc_sd": float(np.std(mcc_observed, ddof=1)),
                "observed_auc_mean": float(np.mean(auc_observed)),
                "observed_auc_sd": float(np.std(auc_observed, ddof=1)),
                "null_mcc_mean": float(np.mean(null_mcc_mean)),
                "null_mcc_sd": float(np.mean(null_mcc_sd)),
                "null_mcc_q95": float(np.mean(null_mcc_q95)),
                "null_auc_mean": float(np.mean(null_auc_mean)),
                "null_auc_sd": float(np.mean(null_auc_sd)),
                "mcc_z_mean": float(np.mean(mcc_z)),
                "mcc_z_min": float(np.min(mcc_z)),
                "auc_z_mean": float(np.mean(auc_z)),
                "mcc_p_max": float(np.max(mcc_p)),
                "auc_p_max": float(np.max(auc_p)),
                "seed_mcc": mcc_observed,
                "seed_auc": auc_observed,
            }
            print(
                f"{method:14s} {split:5s} residues {n_residues:5d} "
                f"MCC {np.mean(mcc_observed):+.3f} (null {np.mean(null_mcc_mean):+.3f}"
                f" +/- {np.mean(null_mcc_sd):.3f}, q95 {np.mean(null_mcc_q95):+.3f}) "
                f"z_min {np.min(mcc_z):.1f} p_max {np.max(mcc_p):.4f} | "
                f"AUC {np.mean(auc_observed):+.3f} (null {np.mean(null_auc_mean):.3f}"
                f" +/- {np.mean(null_auc_sd):.3f})"
            )
        report["permutation_null"][method] = method_block

    output = ROOT / "results" / "followup" / "signal_null" / "analysis.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
