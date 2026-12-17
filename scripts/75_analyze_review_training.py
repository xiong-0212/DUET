"""Analyse the mock-review training matrix.

Inputs
  results/review_training/<variant>/{final}/<method>/seed*.json
  results/large_protocol/final/<method>/seed*.json            (290-record reference)
  results/followup/size_curve/size_{80,160}/final/<method>/seed*.json
  results/review_training/baselines/final/<variant>/seed*.json

Output
  results/review_training/analysis.json
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from sklearn.metrics import matthews_corrcoef

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEEDS = [42, 0, 1, 2, 3, 7, 11, 13, 17, 23]
BENCH = ["TE18", "TL12", "JL10", "RB9"]


def load_final(root: Path, method: str) -> dict[int, dict[str, Any]]:
    folder = root / "final" / method
    output = {}
    for seed in SEEDS:
        path = folder / f"seed{seed}.json"
        if not path.exists():
            continue
        output[seed] = json.loads(path.read_text(encoding="utf-8"))
    return output


def bench_mean(record: dict[str, Any], metric: str) -> float:
    return float(np.mean([record["test"][bench][metric] for bench in BENCH]))


def metric_vector(runs: dict[int, dict[str, Any]], metric: str) -> np.ndarray:
    return np.asarray([bench_mean(runs[seed], metric) for seed in sorted(runs)], dtype=float)


def paired(left: dict[int, dict[str, Any]], right: dict[int, dict[str, Any]], metric: str):
    common = sorted(set(left) & set(right))
    a = np.asarray([bench_mean(left[s], metric) for s in common])
    b = np.asarray([bench_mean(right[s], metric) for s in common])
    delta = a - b
    n = len(delta)
    mean = float(delta.mean())
    se = float(delta.std(ddof=1) / math.sqrt(n))
    half = float(stats.t.ppf(0.975, n - 1) * se)
    _, p = stats.ttest_1samp(delta, 0.0)
    return {
        "n": n,
        "left": float(a.mean()),
        "right": float(b.mean()),
        "delta": mean,
        "ci95": [mean - half, mean + half],
        "p": float(p),
        "seeds_better": int((delta > 0).sum()),
    }


def paired_bench(
    left: dict[int, dict[str, Any]],
    right: dict[int, dict[str, Any]],
    metric: str,
    bench: str,
) -> dict[str, Any]:
    common = sorted(set(left) & set(right))
    a = np.asarray([left[s]["test"][bench][metric] for s in common])
    b = np.asarray([right[s]["test"][bench][metric] for s in common])
    delta = a - b
    n = len(delta)
    mean = float(delta.mean())
    se = float(delta.std(ddof=1) / math.sqrt(n))
    half = float(stats.t.ppf(0.975, n - 1) * se)
    _, p = stats.ttest_1samp(delta, 0.0)
    return {
        "left": float(a.mean()),
        "right": float(b.mean()),
        "delta": mean,
        "ci95": [mean - half, mean + half],
        "p": float(p),
    }


def holm(values: list[float]) -> list[float]:
    order = np.argsort(values)
    m = len(values)
    adjusted = np.empty(m)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * values[index]))
        adjusted[index] = running
    return [float(v) for v in adjusted]


def concat_probs(record: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    labels, probs = [], []
    for bench in BENCH:
        for chain in sorted(record["per_chain"][bench]):
            labels.append(np.asarray(record["per_chain"][bench][chain]["label"], dtype=int))
            probs.append(np.asarray(record["per_chain"][bench][chain]["prob"], dtype=float))
    return np.concatenate(labels), np.concatenate(probs)


def mcc_from_probs(labels: np.ndarray, probs: np.ndarray, threshold: float) -> float:
    prediction = (probs >= threshold).astype(int)
    if prediction.min() == prediction.max():
        return 0.0
    return float(matthews_corrcoef(labels, prediction))


def subset_ensemble(
    members: list[dict[str, Any]],
    threshold: float,
) -> float:
    scores = []
    for bench in BENCH:
        labels = np.concatenate(
            [
                np.asarray(members[0]["per_chain"][bench][c]["label"], dtype=int)
                for c in sorted(members[0]["per_chain"][bench])
            ]
        )
        probs = []
        for member in members:
            block = member["per_chain"][bench]
            probs.append(
                np.concatenate(
                    [
                        np.asarray(block[c]["prob"], dtype=float)
                        for c in sorted(block)
                    ]
                )
            )
        scores.append(mcc_from_probs(labels, np.mean(probs, axis=0), threshold))
    return float(np.mean(scores))


def seed_ensemble_control(runs: dict[int, dict[str, Any]], threshold: float) -> dict[str, Any]:
    seeds = sorted(runs)
    values = []
    for combo in itertools.combinations(seeds, 3):
        values.append(subset_ensemble([runs[s] for s in combo], threshold))
    values = np.asarray(values)
    return {
        "triplets": len(values),
        "mean": float(values.mean()),
        "ci95": [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))],
        "max": float(values.max()),
    }


def main() -> int:
    review = ROOT / "results" / "review_training"
    base = ROOT / "results" / "large_protocol"
    size_curve = ROOT / "results" / "followup" / "size_curve"
    report: dict[str, Any] = {}

    # ---------------------------------------------------------------- benchmark construction
    construction = {}
    clean = {
        "cobra": load_final(base, "cobra"),
        "duet_ensemble": load_final(base, "duet_ensemble"),
    }
    for variant in ("raw388", "union", "modal"):
        if not (review / variant / "final" / "cobra").exists():
            continue
        runs = {
            "cobra": load_final(review / variant, "cobra"),
            "duet_ensemble": load_final(review / variant, "duet_ensemble"),
        }
        entry = {
            "contrast": {},
            "per_benchmark": {},
            "shift_from_clean": {},
        }
        for metric in ("MCC", "AUC", "AUPRC"):
            entry["contrast"][metric] = paired(runs["duet_ensemble"], runs["cobra"], metric)
            entry["shift_from_clean"][metric] = {
                "duet": paired(runs["duet_ensemble"], clean["duet_ensemble"], metric),
                "cobra": paired(runs["cobra"], clean["cobra"], metric),
            }
        for bench in BENCH:
            entry["per_benchmark"][bench] = paired_bench(
                runs["duet_ensemble"], runs["cobra"], "MCC", bench
            )
        construction[variant] = entry
    ps = [
        construction[v]["contrast"]["MCC"]["p"]
        for v in construction
    ]
    for variant, adjusted in zip(construction, holm(ps)):
        construction[variant]["contrast"]["MCC"]["p_holm"] = adjusted
    report["benchmark_construction"] = construction

    # ---------------------------------------------------------------- label variants
    labels = {}
    for variant in ("union", "modal"):
        if variant not in construction:
            continue
        labels[variant] = construction[variant]["contrast"]
    report["label_variants"] = labels

    # ---------------------------------------------------------------- resource curve
    curve = {}
    for size, root in (
        (40, review / "size40"),
        (80, size_curve / "size_80"),
        (160, size_curve / "size_160"),
        (220, review / "size220"),
        (290, base),
    ):
        for method in ("cobra", "duet_ensemble"):
            runs = load_final(root, method)
            if len(runs) != len(SEEDS):
                continue
            curve.setdefault(method, {})[size] = {
                metric: metric_vector(runs, metric).tolist() for metric in ("MCC", "AUC", "AUPRC")
            }
    interaction = {}
    if "duet_ensemble" in curve and "cobra" in curve:
        sizes = sorted(set(curve["duet_ensemble"]) & set(curve["cobra"]))
        if len(sizes) >= 3:
            delta = []
            logsize = []
            for size in sizes:
                a = np.asarray(curve["duet_ensemble"][size]["MCC"])
                b = np.asarray(curve["cobra"][size]["MCC"])
                delta.extend((a - b).tolist())
                logsize.extend([math.log(size)] * len(a))
            delta = np.asarray(delta)
            logsize = np.asarray(logsize)
            slope, intercept, r_value, p_value, std_err = stats.linregress(logsize, delta)
            interaction["delta_on_log_size"] = {
                "slope": float(slope),
                "se": float(std_err),
                "p": float(p_value),
                "intercept": float(intercept),
                "sizes": sizes,
            }
    report["resource_curve"] = {"values": curve, "interaction": interaction}

    # ---------------------------------------------------------------- matched baselines
    baselines = {}
    baseline_root = review / "baselines"
    reference = load_final(base, "cobra")
    for variant in ("cobra_rnafm", "cobra_ss", "cobra_focal", "cobra_narrow"):
        runs = load_final(baseline_root, variant)
        if len(runs) != len(SEEDS):
            continue
        baselines[variant] = {
            metric: paired(runs, reference, metric) for metric in ("MCC", "AUC", "AUPRC")
        }
    if baselines:
        ps = [baselines[v]["MCC"]["p"] for v in baselines]
        for variant, adjusted in zip(baselines, holm(ps)):
            baselines[variant]["MCC"]["p_holm"] = adjusted
    report["matched_baselines"] = baselines

    # ---------------------------------------------------------------- ensemble controls
    control = {}
    if (base / "final" / "cobra" / "seed42.json").exists():
        cobra_all = load_final(base, "cobra")
        control["cobra_three_seed_ensemble"] = seed_ensemble_control(cobra_all, 0.30)
    if (base / "final" / "duet_graph" / "seed42.json").exists():
        graph_all = load_final(base, "duet_graph")
        control["graph_three_seed_ensemble"] = seed_ensemble_control(graph_all, 0.50)
    if (base / "final" / "duet_ensemble" / "seed42.json").exists():
        ensemble_runs = load_final(base, "duet_ensemble")
        control["duet_ensemble_mean"] = float(
            np.mean([bench_mean(ensemble_runs[s], "MCC") for s in sorted(ensemble_runs)])
        )
    report["ensemble_controls"] = control

    diversity = {}
    for method in ("duet_graph", "duet_tcn", "duet_dense", "cobra"):
        runs = load_final(base, method)
        if not runs:
            continue
        seeds = sorted(runs)
        correlations = []
        for left, right in itertools.combinations(seeds, 2):
            _, p_left = concat_probs(runs[left])
            _, p_right = concat_probs(runs[right])
            correlations.append(float(np.corrcoef(p_left, p_right)[0, 1]))
        diversity[method] = {
            "mean_pairwise_seed_correlation": float(np.mean(correlations)),
            "pairs": len(correlations),
        }
    towers = {}
    runs_graph = load_final(base, "duet_graph")
    runs_tcn = load_final(base, "duet_tcn")
    runs_dense = load_final(base, "duet_dense")
    for seed in sorted(set(runs_graph) & set(runs_tcn) & set(runs_dense)):
        _, pg = concat_probs(runs_graph[seed])
        _, pt = concat_probs(runs_tcn[seed])
        _, pd = concat_probs(runs_dense[seed])
        towers[seed] = {
            "graph_tcn": float(np.corrcoef(pg, pt)[0, 1]),
            "graph_dense": float(np.corrcoef(pg, pd)[0, 1]),
            "tcn_dense": float(np.corrcoef(pt, pd)[0, 1]),
        }
    report["diversity"] = {
        "seeds": diversity,
        "tower_pair_correlation": {
            "means": {
                key: float(np.mean([towers[s][key] for s in towers]))
                for key in ("graph_tcn", "graph_dense", "tcn_dense")
            }
        },
    }

    path = review / "analysis.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1)[:4000])
    print("wrote", path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
