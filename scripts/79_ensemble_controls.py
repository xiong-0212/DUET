from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

from duet_clean.comparison import holm_adjust, paired_test  # noqa: E402
from duet_clean.large_training import select_cv_hyperparameters  # noqa: E402
from duet_clean.metrics import compute_metrics  # noqa: E402


SEEDS = [42, 0, 1, 2, 3, 7, 11, 13, 17, 23]
FOUR_SPLITS = ["TE18", "TL12", "JL10", "RB9"]
THREE_SPLITS = ["TE18", "TL12", "JL10"]
METRICS = ["MCC", "AUC", "AUPRC", "F1", "Precision", "Recall", "GMean"]
METRIC_TAGS = {
    "MCC": "MCC",
    "AUC": "AUC",
    "AUPRC": "AUPRC",
    "F1": "FOne",
    "Precision": "Precision",
    "Recall": "Recall",
    "GMean": "GMean",
}
RESULTS_ROOT = ROOT / "results" / "large_protocol"
OUTPUT_ROOT = ROOT / "results" / "followup" / "ensemble_controls"
ALL_METRICS_PATH = (
    ROOT / "results" / "followup" / "all_metric_stats" / "all_metrics.json"
)
EFFICIENCY_PATH = ROOT / "results" / "efficiency" / "efficiency.json"
PAPER_NUMBERS = (
    ROOT / "paper1" / "nature_version" / "numbers_ensemble.tex"
)


VARIANTS: dict[str, dict[str, Any]] = {
    "duet_full": {
        "members": ["duet_graph", "duet_tcn", "duet_dense"],
        "splits": FOUR_SPLITS,
    },
    "tower_graph_tcn": {
        "members": ["duet_graph", "duet_tcn"],
        "splits": FOUR_SPLITS,
    },
    "tower_graph_dense": {
        "members": ["duet_graph", "duet_dense"],
        "splits": FOUR_SPLITS,
    },
    "tower_tcn_dense": {
        "members": ["duet_tcn", "duet_dense"],
        "splits": FOUR_SPLITS,
    },
    "same_arch_rgcn_three_inputs": {
        "members": ["graph_seq3d", "graph_seqss3d", "rgcn_ernie"],
        "splits": THREE_SPLITS,
    },
    "same_arch_grassp_two_encoders": {
        "members": ["grassp_rnafm", "grassp_ernie"],
        "splits": THREE_SPLITS,
    },
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def merge_per_chain(
    member_payloads: list[dict[str, dict[str, Any]]],
    split: str,
) -> dict[str, dict[str, Any]]:
    reference = member_payloads[0][split]
    merged: dict[str, dict[str, Any]] = {}
    for rna_id in sorted(reference):
        labels = np.asarray(reference[rna_id]["label"], dtype=int)
        probabilities = []
        for payload in member_payloads:
            value = payload[split][rna_id]
            if labels.tolist() != value["label"]:
                raise ValueError(
                    f"{split}/{rna_id}: label mismatch across ensemble members"
                )
            probabilities.append(np.asarray(value["prob"], dtype=float))
        merged[rna_id] = {
            "label": labels.tolist(),
            "prob": np.mean(probabilities, axis=0).tolist(),
        }
    return merged


def merge_split(
    members: list[str],
    split: str,
    seed: int | None = None,
    fold: int | None = None,
) -> dict[str, dict[str, Any]]:
    payloads = []
    for member in members:
        if fold is not None:
            path = RESULTS_ROOT / "cv" / member / f"seed42_fold{fold}.json"
            payload = load_json(path)["per_chain"]
        else:
            if seed is None:
                raise ValueError("seed is required for final predictions")
            path = RESULTS_ROOT / "final" / member / f"seed{seed}.json"
            payload = load_json(path)["per_chain"]
        payloads.append(payload)
    return merge_per_chain(payloads, split)


def pooled_mcc(
    per_chain: dict[str, dict[str, Any]],
    threshold: float,
) -> float:
    labels = np.concatenate(
        [np.asarray(value["label"], dtype=int) for value in per_chain.values()]
    )
    probabilities = np.concatenate(
        [np.asarray(value["prob"], dtype=float) for value in per_chain.values()]
    )
    return float(compute_metrics(labels, probabilities, threshold)["MCC"])


def select_threshold(members: list[str]) -> dict[str, Any]:
    folds = []
    for fold in range(5):
        folds.append(
            {
                "selected_epoch": 0,
                "per_chain": {
                    "val": merge_split(
                        members,
                        "val",
                        fold=fold,
                    )
                },
            }
        )
    return select_cv_hyperparameters(folds)


def evaluate_variant(
    name: str,
    members: list[str],
    splits: list[str],
) -> dict[str, Any]:
    selected = select_threshold(members)
    threshold = float(selected["threshold"])
    per_seed: dict[str, Any] = {}
    seed_values = []
    split_values: dict[str, list[float]] = {split: [] for split in splits}

    for seed in SEEDS:
        split_metrics = {}
        for split in splits:
            per_chain = merge_split(members, split, seed=seed)
            labels = np.concatenate(
                [
                    np.asarray(value["label"], dtype=int)
                    for value in per_chain.values()
                ]
            )
            probabilities = np.concatenate(
                [
                    np.asarray(value["prob"], dtype=float)
                    for value in per_chain.values()
                ]
            )
            metrics = compute_metrics(labels, probabilities, threshold)
            split_metrics[split] = metrics
            split_values[split].append(float(metrics["MCC"]))
        average_mcc = float(
            np.mean([split_metrics[split]["MCC"] for split in splits])
        )
        seed_values.append(average_mcc)
        per_seed[str(seed)] = {
            "average_mcc": average_mcc,
            "splits": split_metrics,
        }

    seed_array = np.asarray(seed_values, dtype=float)
    return {
        "name": name,
        "members": members,
        "splits": splits,
        "threshold": threshold,
        "threshold_source": "pooled out-of-fold member-averaged predictions",
        "cv_oof_mcc": float(
            selected["oof_metrics_at_selected_threshold"]["MCC"]
        ),
        "mean_mcc": float(seed_array.mean()),
        "sd_mcc": float(seed_array.std(ddof=1)),
        "seed_values": seed_array.tolist(),
        "per_split_mean": {
            split: float(np.mean(values))
            for split, values in split_values.items()
        },
        "per_seed": per_seed,
    }


def evaluate_single(method: str, splits: list[str]) -> dict[str, Any]:
    per_metric: dict[str, list[float]] = {metric: [] for metric in METRICS}
    for seed in SEEDS:
        result = load_json(RESULTS_ROOT / "final" / method / f"seed{seed}.json")
        for metric in METRICS:
            per_metric[metric].append(
                float(
                    np.mean(
                        [result["test"][split][metric] for split in splits]
                    )
                )
            )
    mcc_array = np.asarray(per_metric["MCC"], dtype=float)
    return {
        "method": method,
        "splits": splits,
        "mean_mcc": float(mcc_array.mean()),
        "sd_mcc": float(mcc_array.std(ddof=1)),
        "seed_values": mcc_array.tolist(),
        "metrics": {
            metric: {
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)),
                "seed_values": values,
            }
            for metric, values in per_metric.items()
        },
    }


def variant_metric_seed_values(
    variant: dict[str, Any],
) -> dict[str, np.ndarray]:
    output = {}
    splits = variant["splits"]
    for metric in METRICS:
        output[metric] = np.asarray(
            [
                np.mean(
                    [
                        variant["per_seed"][str(seed)]["splits"][split][metric]
                        for split in splits
                    ]
                )
                for seed in SEEDS
            ],
            dtype=float,
        )
    return output


def build_operational_comparison() -> dict[str, Any]:
    all_metrics = load_json(ALL_METRICS_PATH)
    efficiency = load_json(EFFICIENCY_PATH)
    families = {
        "internal": "structure_3split",
        "external": "external_independent_2split",
    }
    performance: dict[str, Any] = {}
    for set_name, family in families.items():
        performance[set_name] = {}
        for metric in ["MCC", "AUC", "AUPRC"]:
            row = all_metrics["families"][family][metric][
                "grassp_rnafm_vs_duet_ensemble"
            ]
            performance[set_name][metric] = {
                "duet": float(row["second_mean"]),
                "grassp": float(row["first_mean"]),
                "delta_duet_minus_grassp": float(-row["mean_difference"]),
                "p_holm": float(row["p_holm"]),
            }
    params = efficiency["parameter_counts"]
    latency = efficiency["latency"]
    return {
        "performance": performance,
        "parameter_ratio_duet_over_grassp": float(
            params["DUET ensemble"] / params["GRASSP RNA-FM"]
        ),
        "latency_ratio_duet_over_grassp": float(
            latency["DUET ensemble"]["ms_per_chain"]
            / latency["GRASSP RNA-FM"]["ms_per_chain"]
        ),
    }


def add_holm(comparisons: dict[str, dict[str, Any]]) -> None:
    keys = list(comparisons)
    adjusted = holm_adjust(
        [float(comparisons[key]["p"]) for key in keys]
    )
    for key, value in zip(keys, adjusted):
        comparisons[key]["p_holm"] = float(value)


def fmt(value: float) -> str:
    return f"{value:.3f}"


def fmt_signed(value: float) -> str:
    return f"{value:+.3f}"


def fmt_p(value: float) -> str:
    if value >= 0.001:
        return f"{value:.3f}"
    exponent = int(np.floor(np.log10(value)))
    mantissa = value / (10 ** exponent)
    return f"\\ensuremath{{{mantissa:.1f}\\times10^{{{exponent}}}}}"


def fmt_p_fine(value: float) -> str:
    if value >= 0.01:
        return f"{value:.3f}"
    if value >= 0.001:
        return f"{value:.4f}"
    exponent = int(np.floor(np.log10(value)))
    mantissa = value / (10 ** exponent)
    return f"\\ensuremath{{{mantissa:.1f}\\times10^{{{exponent}}}}}"


def write_numbers_macros(report: dict[str, Any]) -> None:
    variants = report["variants"]
    comparisons = report["comparisons"]
    lines = [
        "% Generated by scripts/79_ensemble_controls.py. Do not edit by hand.",
    ]

    def add(name: str, value: str) -> None:
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    full = variants["duet_full"]
    add("AblFullMCC", fmt(full["mean_mcc"]))
    add("AblFullSD", fmt(full["sd_mcc"]))
    add("AblFullThreshold", f"{full['threshold']:.2f}")
    add("AblFullOOF", fmt(full["cv_oof_mcc"]))

    pair_specs = [
        ("tower_graph_tcn", "AblGraphTcn"),
        ("tower_graph_dense", "AblGraphDense"),
        ("tower_tcn_dense", "AblTcnDense"),
    ]
    for key, tag in pair_specs:
        item = variants[key]
        comparison = comparisons["tower_pairs_vs_full"][key]
        add(f"{tag}MCC", fmt(item["mean_mcc"]))
        add(f"{tag}SD", fmt(item["sd_mcc"]))
        add(f"{tag}Threshold", f"{item['threshold']:.2f}")
        add(f"{tag}OOF", fmt(item["cv_oof_mcc"]))
        add(f"{tag}Delta", fmt_signed(comparison["mean_difference"]))
        add(f"{tag}Lo", fmt_signed(comparison["ci95"][0]))
        add(f"{tag}Hi", fmt_signed(comparison["ci95"][1]))
        add(f"{tag}PHolm", fmt_p(comparison["p_holm"]))

    duet_three = evaluate_single("duet_ensemble", THREE_SPLITS)
    add("AblDuetThreeMCC", fmt(duet_three["mean_mcc"]))
    add("AblDuetThreeSD", fmt(duet_three["sd_mcc"]))

    same_specs = [
        (
            "same_arch_rgcn_three_inputs",
            "same_arch_rgcn_three_inputs",
            "graph_seq3d",
            "SameRgcn",
        ),
        (
            "same_arch_grassp_two_encoders",
            "same_arch_grassp_two_encoders",
            "grassp_rnafm",
            "SameGrassp",
        ),
    ]
    for key, _, reference_method, tag in same_specs:
        item = variants[key]
        single = report["single_models"][reference_method]
        vs_single = comparisons["same_arch_vs_single"][key]
        vs_duet = comparisons["same_arch_vs_duet_three"][key]
        add(f"{tag}MCC", fmt(item["mean_mcc"]))
        add(f"{tag}SD", fmt(item["sd_mcc"]))
        add(f"{tag}Threshold", f"{item['threshold']:.2f}")
        add(f"{tag}OOF", fmt(item["cv_oof_mcc"]))
        add(f"{tag}SingleMCC", fmt(single["mean_mcc"]))
        add(f"{tag}SingleSD", fmt(single["sd_mcc"]))
        add(
            f"{tag}VsSingleDelta",
            fmt_signed(vs_single["mean_difference"]),
        )
        add(
            f"{tag}VsSingleLo",
            fmt_signed(vs_single["ci95"][0]),
        )
        add(
            f"{tag}VsSingleHi",
            fmt_signed(vs_single["ci95"][1]),
        )
        add(f"{tag}VsSinglePHolm", fmt_p(vs_single["p_holm"]))
        add(f"{tag}VsDuetDelta", fmt_signed(vs_duet["mean_difference"]))
        add(f"{tag}VsDuetLo", fmt_signed(vs_duet["ci95"][0]))
        add(f"{tag}VsDuetHi", fmt_signed(vs_duet["ci95"][1]))
        add(f"{tag}VsDuetPHolm", fmt_p(vs_duet["p_holm"]))

    grassp_metric_comparisons = comparisons[
        "same_arch_vs_duet_three_metrics"
    ]["same_arch_grassp_two_encoders"]
    grassp_vectors = variant_metric_seed_values(
        variants["same_arch_grassp_two_encoders"]
    )
    duet_three_metrics = report["single_models"]["duet_ensemble_three"][
        "metrics"
    ]
    for metric, tag in METRIC_TAGS.items():
        duet_mean = float(
            np.mean(duet_three_metrics[metric]["seed_values"])
        )
        grassp_mean = float(np.mean(grassp_vectors[metric]))
        comparison = grassp_metric_comparisons[metric]
        add(f"DualDuet{tag}", fmt(duet_mean))
        add(f"DualGrassp{tag}", fmt(grassp_mean))
        add(f"DualDelta{tag}", fmt_signed(comparison["mean_difference"]))
        add(f"DualPHolm{tag}", fmt_p_fine(comparison["p_holm"]))

    operational = report["operational_comparison"]
    for set_name, tag in [("internal", "Internal"), ("external", "External")]:
        for metric, metric_tag in [
            ("MCC", "MCC"),
            ("AUC", "AUC"),
            ("AUPRC", "AUPRC"),
        ]:
            row = operational["performance"][set_name][metric]
            add(f"Ops{tag}Duet{metric_tag}", fmt(row["duet"]))
            add(f"Ops{tag}Grassp{metric_tag}", fmt(row["grassp"]))
            add(
                f"Ops{tag}Delta{metric_tag}",
                fmt_signed(row["delta_duet_minus_grassp"]),
            )
            add(
                f"Ops{tag}PHolm{metric_tag}",
                fmt_p_fine(row["p_holm"]),
            )
    add(
        "OpsParamRatio",
        f"{operational['parameter_ratio_duet_over_grassp']:.1f}",
    )
    add(
        "OpsLatencyRatio",
        f"{operational['latency_ratio_duet_over_grassp']:.1f}",
    )

    PAPER_NUMBERS.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_markdown(report: dict[str, Any]) -> None:
    variants = report["variants"]
    comparisons = report["comparisons"]
    lines = [
        "# Ensemble ablation and same-architecture input controls",
        "",
        "No model was retrained. Member probabilities were averaged equally, and",
        "the decision threshold for each composed predictor was selected from",
        "pooled out-of-fold predictions using the same rule as the primary ensemble.",
        "",
        "## DUET tower ablations on four internal benchmarks",
        "",
        "| Predictor | Members | MCC | Delta vs DUET | 95% CI | Holm p |",
        "|:--|:--|--:|--:|:--|--:|",
    ]
    full = variants["duet_full"]
    lines.append(
        f"| DUET ensemble | graph + TCN + dense | {full['mean_mcc']:.3f} | "
        f"reference | -- | -- |"
    )
    for key, label in [
        ("tower_graph_tcn", "graph + TCN"),
        ("tower_graph_dense", "graph + dense"),
        ("tower_tcn_dense", "TCN + dense"),
    ]:
        item = variants[key]
        comparison = comparisons["tower_pairs_vs_full"][key]
        lines.append(
            f"| {label} | {', '.join(item['members'])} | "
            f"{item['mean_mcc']:.3f} | "
            f"{comparison['mean_difference']:+.3f} | "
            f"{comparison['ci95'][0]:+.3f} to {comparison['ci95'][1]:+.3f} | "
            f"{comparison['p_holm']:.4g} |"
        )
    lines += [
        "",
        "## Same-architecture heterogeneous-input ensembles on three shared benchmarks",
        "",
        "| Predictor | MCC | Matched single | Delta vs single | Holm p | Delta vs DUET | Holm p |",
        "|:--|--:|--:|--:|--:|--:|--:|",
    ]
    for key, label, ref in [
        ("same_arch_rgcn_three_inputs", "R-GCN three-input ensemble", "graph_seq3d"),
        (
            "same_arch_grassp_two_encoders",
            "GRASSP two-encoder ensemble",
            "grassp_rnafm",
        ),
    ]:
        item = variants[key]
        single = report["single_models"][ref]
        vs_single = comparisons["same_arch_vs_single"][key]
        vs_duet = comparisons["same_arch_vs_duet_three"][key]
        lines.append(
            f"| {label} | {item['mean_mcc']:.3f} | "
            f"{single['mean_mcc']:.3f} | "
            f"{vs_single['mean_difference']:+.3f} | "
            f"{vs_single['p_holm']:.4g} | "
            f"{vs_duet['mean_difference']:+.3f} | "
            f"{vs_duet['p_holm']:.4g} |"
        )
    lines += [
        "",
        "The DUET ensemble mean on the same three benchmarks is "
        f"{report['single_models']['duet_ensemble_three']['mean_mcc']:.3f}.",
        "",
    ]
    lines += [
        "## GRASSP two-encoder ensemble versus DUET, seven internal metrics",
        "",
        "| Metric | DUET | GRASSP ensemble | Delta (GRASSP - DUET) | Holm p |",
        "|:--|--:|--:|--:|--:|",
    ]
    grassp_vectors = variant_metric_seed_values(
        variants["same_arch_grassp_two_encoders"]
    )
    duet_metrics = report["single_models"]["duet_ensemble_three"]["metrics"]
    comparisons_metrics = comparisons[
        "same_arch_vs_duet_three_metrics"
    ]["same_arch_grassp_two_encoders"]
    for metric in METRICS:
        comparison = comparisons_metrics[metric]
        lines.append(
            f"| {metric} | {np.mean(duet_metrics[metric]['seed_values']):.3f} | "
            f"{np.mean(grassp_vectors[metric]):.3f} | "
            f"{comparison['mean_difference']:+.3f} | "
            f"{comparison['p_holm']:.4g} |"
        )
    lines += [
        "",
        "## Operational comparison, GRASSP RNA-FM versus DUET",
        "",
        f"Parameter ratio (DUET / GRASSP): "
        f"{report['operational_comparison']['parameter_ratio_duet_over_grassp']:.1f}x.",
        f"Latency ratio (DUET / GRASSP): "
        f"{report['operational_comparison']['latency_ratio_duet_over_grassp']:.1f}x.",
        "",
        "| Set | Metric | DUET | GRASSP RNA-FM | Delta (DUET - GRASSP) | Holm p |",
        "|:--|:--|--:|--:|--:|--:|",
    ]
    for set_name, label in [
        ("internal", "Internal, 3 shared"),
        ("external", "External, 2 sets"),
    ]:
        for metric in ["MCC", "AUC", "AUPRC"]:
            row = report["operational_comparison"]["performance"][set_name][
                metric
            ]
            lines.append(
                f"| {label} | {metric} | {row['duet']:.3f} | "
                f"{row['grassp']:.3f} | "
                f"{row['delta_duet_minus_grassp']:+.3f} | "
                f"{row['p_holm']:.4g} |"
            )
    (OUTPUT_ROOT / "ENSEMBLE_CONTROLS.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main() -> int:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    variant_reports = {
        name: evaluate_variant(name, spec["members"], spec["splits"])
        for name, spec in VARIANTS.items()
    }

    single_models = {
        "duet_graph": evaluate_single("duet_graph", FOUR_SPLITS),
        "duet_tcn": evaluate_single("duet_tcn", FOUR_SPLITS),
        "duet_dense": evaluate_single("duet_dense", FOUR_SPLITS),
        "duet_ensemble": evaluate_single("duet_ensemble", FOUR_SPLITS),
        "graph_seq3d": evaluate_single("graph_seq3d", THREE_SPLITS),
        "graph_seqss3d": evaluate_single("graph_seqss3d", THREE_SPLITS),
        "rgcn_ernie": evaluate_single("rgcn_ernie", THREE_SPLITS),
        "grassp_rnafm": evaluate_single("grassp_rnafm", THREE_SPLITS),
        "grassp_ernie": evaluate_single("grassp_ernie", THREE_SPLITS),
        "duet_ensemble_three": evaluate_single(
            "duet_ensemble",
            THREE_SPLITS,
        ),
    }

    full_values = np.asarray(
        variant_reports["duet_full"]["seed_values"],
        dtype=float,
    )
    tower_comparisons = {}
    for key in ["tower_graph_tcn", "tower_graph_dense", "tower_tcn_dense"]:
        values = np.asarray(
            variant_reports[key]["seed_values"],
            dtype=float,
        )
        tower_comparisons[key] = paired_test(values, full_values)
    add_holm(tower_comparisons)

    same_vs_single = {}
    same_vs_duet = {}
    duet_three_values = np.asarray(
        single_models["duet_ensemble_three"]["seed_values"],
        dtype=float,
    )
    for key, reference in [
        ("same_arch_rgcn_three_inputs", "graph_seq3d"),
        ("same_arch_grassp_two_encoders", "grassp_rnafm"),
    ]:
        values = np.asarray(
            variant_reports[key]["seed_values"],
            dtype=float,
        )
        reference_values = np.asarray(
            single_models[reference]["seed_values"],
            dtype=float,
        )
        same_vs_single[key] = paired_test(values, reference_values)
        same_vs_duet[key] = paired_test(values, duet_three_values)
    add_holm(same_vs_single)
    add_holm(same_vs_duet)

    variant_metric_values = {
        key: variant_metric_seed_values(variant_reports[key])
        for key in [
            "same_arch_rgcn_three_inputs",
            "same_arch_grassp_two_encoders",
        ]
    }
    duet_three_metrics = single_models["duet_ensemble_three"]["metrics"]
    metric_comparisons: dict[str, Any] = {}
    for key in [
        "same_arch_rgcn_three_inputs",
        "same_arch_grassp_two_encoders",
    ]:
        comparisons_for_key = {
            metric: paired_test(
                variant_metric_values[key][metric],
                np.asarray(
                    duet_three_metrics[metric]["seed_values"],
                    dtype=float,
                ),
            )
            for metric in METRICS
        }
        add_holm(comparisons_for_key)
        metric_comparisons[key] = comparisons_for_key

    operational = build_operational_comparison()

    report = {
        "protocol": {
            "seeds": SEEDS,
            "four_splits": FOUR_SPLITS,
            "three_splits": THREE_SPLITS,
            "combination_rule": "equal-weight mean of member probabilities",
            "threshold_rule": (
                "maximum pooled out-of-fold MCC on the five common folds"
            ),
            "no_retraining": True,
            "holm_families": {
                "tower_pairs_vs_full": 3,
                "same_arch_vs_single": 2,
                "same_arch_vs_duet_three": 2,
                "same_arch_vs_duet_three_metrics": 7,
            },
        },
        "variants": variant_reports,
        "single_models": single_models,
        "operational_comparison": operational,
        "comparisons": {
            "tower_pairs_vs_full": tower_comparisons,
            "same_arch_vs_single": same_vs_single,
            "same_arch_vs_duet_three": same_vs_duet,
            "same_arch_vs_duet_three_metrics": metric_comparisons,
        },
    }
    (OUTPUT_ROOT / "ensemble_controls.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_numbers_macros(report)
    write_markdown(report)
    print(
        json.dumps(
            {
                "output": str(
                    (OUTPUT_ROOT / "ensemble_controls.json").relative_to(ROOT)
                ),
                "numbers": str(PAPER_NUMBERS.relative_to(ROOT)),
                "tower_pairs": {
                    key: round(value["mean_difference"], 4)
                    for key, value in tower_comparisons.items()
                },
                "same_arch_vs_duet": {
                    key: round(value["mean_difference"], 4)
                    for key, value in same_vs_duet.items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
