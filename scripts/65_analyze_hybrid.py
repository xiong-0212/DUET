from __future__ import annotations

import json
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

from duet_clean.large_stats import (  # noqa: E402
    apply_holm,
    chain_bootstrap_compare,
    compare_runs,
    summarize,
    write_json_result,
)


SEEDS = [42, 0, 1, 2, 3, 7, 11, 13, 17, 23]
SPLITS = ["TE18", "TL12", "JL10"]
EXTERNAL_SPLITS = ["external_jiang", "time_dependent"]
METHODS = {
    "duet_hybrid_struct": "results/nature_candidates",
    "duet_ensemble": "results/large_protocol",
    "grassp_rnafm": "results/large_protocol",
    "grassp_ernie": "results/large_protocol",
}


def load(method: str, root: str) -> list[dict]:
    return [
        json.loads(
            (ROOT / root / "final" / method / f"seed{seed}.json").read_text(
                encoding="utf-8"
            )
        )
        for seed in SEEDS
    ]


def load_external(method: str, root: str) -> list[dict]:
    return [
        json.loads(
            (
                ROOT
                / root
                / "external"
                / f"{method}_seed{seed}.json"
            ).read_text(encoding="utf-8")
        )
        for seed in SEEDS
    ]


def main() -> int:
    runs = {method: load(method, root) for method, root in METHODS.items()}
    external_runs = {
        method: load_external(method, root)
        for method, root in METHODS.items()
    }
    summaries = {method: summarize(values, SPLITS) for method, values in runs.items()}
    external_summaries = {
        method: summarize(values, EXTERNAL_SPLITS)
        for method, values in external_runs.items()
    }

    comparisons = {
        "hybrid_vs_grassp_rnafm": compare_runs(
            runs["duet_hybrid_struct"], runs["grassp_rnafm"], SPLITS
        ),
        "hybrid_vs_grassp_ernie": compare_runs(
            runs["duet_hybrid_struct"], runs["grassp_ernie"], SPLITS
        ),
        "hybrid_vs_duet_ensemble": compare_runs(
            runs["duet_hybrid_struct"], runs["duet_ensemble"], SPLITS
        ),
    }
    apply_holm(comparisons)
    bootstrap = {
        name: chain_bootstrap_compare(
            runs[first],
            runs[second],
            SPLITS,
            n_resamples=2000,
            seed=20261024,
        )
        for name, first, second in [
            ("hybrid_vs_grassp_rnafm", "duet_hybrid_struct", "grassp_rnafm"),
            ("hybrid_vs_grassp_ernie", "duet_hybrid_struct", "grassp_ernie"),
            ("hybrid_vs_duet_ensemble", "duet_hybrid_struct", "duet_ensemble"),
        ]
    }
    external_comparisons = {
        "hybrid_vs_grassp_rnafm": compare_runs(
            external_runs["duet_hybrid_struct"],
            external_runs["grassp_rnafm"],
            EXTERNAL_SPLITS,
        ),
        "hybrid_vs_grassp_ernie": compare_runs(
            external_runs["duet_hybrid_struct"],
            external_runs["grassp_ernie"],
            EXTERNAL_SPLITS,
        ),
        "hybrid_vs_duet_ensemble": compare_runs(
            external_runs["duet_hybrid_struct"],
            external_runs["duet_ensemble"],
            EXTERNAL_SPLITS,
        ),
    }
    apply_holm(external_comparisons)
    external_bootstrap = {
        name: chain_bootstrap_compare(
            external_runs[first],
            external_runs[second],
            EXTERNAL_SPLITS,
            n_resamples=2000,
            seed=20261024,
        )
        for name, first, second in [
            ("hybrid_vs_grassp_rnafm", "duet_hybrid_struct", "grassp_rnafm"),
            ("hybrid_vs_grassp_ernie", "duet_hybrid_struct", "grassp_ernie"),
            ("hybrid_vs_duet_ensemble", "duet_hybrid_struct", "duet_ensemble"),
        ]
    }
    selected = json.loads(
        (
            ROOT
            / "results/nature_candidates/cv/duet_hybrid_struct/selected.json"
        ).read_text(encoding="utf-8")
    )
    report = {
        "method": "duet_hybrid_struct",
        "information_budget": (
            "DUET sequence ensemble plus two GRASSP encoders that use 3D graph edges"
        ),
        "selection": selected,
        "summaries": summaries,
        "same_seed_comparisons": comparisons,
        "chain_bootstrap": bootstrap,
        "external_summaries": external_summaries,
        "external_same_seed_comparisons": external_comparisons,
        "external_chain_bootstrap": external_bootstrap,
    }
    write_json_result("results/nature_candidates/HYBRID_RESULTS.json", report)

    lines = [
        "# Hybrid structural ensemble",
        "",
        "This experiment asks whether a sequence-only ensemble can improve the "
        "structure-available regime when combined with two 3D-informed GRASSP encoders.",
        "",
        "Weights and threshold were selected on pooled out-of-fold predictions only.",
        "",
        f"- weights: `{selected['weights']}`",
        f"- threshold: `{selected['threshold']:.3f}`",
        f"- OOF MCC: `{selected['oof_mcc']:.4f}`",
        "",
        "| Method | Mean MCC | TE18 | TL12 | JL10 |",
        "|:--|--:|--:|--:|--:|",
    ]
    for method, summary in summaries.items():
        per = summary["per_split"]
        lines.append(
            f"| {method} | {summary['average']['mean']:.4f} | "
            f"{per['TE18']['mean']:.4f} | {per['TL12']['mean']:.4f} | "
            f"{per['JL10']['mean']:.4f} |"
        )
    lines += [
        "",
        "| Comparison | Delta | 95% CI | raw p | Holm p |",
        "|:--|--:|:--|--:|--:|",
    ]
    for name, value in comparisons.items():
        lines.append(
            f"| {name} | {value['mean_difference']:+.4f} | "
            f"{value['ci95'][0]:+.4f} to {value['ci95'][1]:+.4f} | "
            f"{value['p']:.4g} | {value['p_holm']:.4g} |"
        )
    lines += [
        "",
        "| Chain bootstrap | Delta | 95% CI | p |",
        "|:--|--:|:--|--:|",
    ]
    for name, value in bootstrap.items():
        lines.append(
            f"| {name} | {value['observed_delta']:+.4f} | "
            f"{value['ci95'][0]:+.4f} to {value['ci95'][1]:+.4f} | "
            f"{value['p_two_sided']:.4g} |"
        )
    lines += [
        "",
        "## External transport",
        "",
        "| Method | Mean MCC | Jiang | Time-dependent |",
        "|:--|--:|--:|--:|",
    ]
    for method, summary in external_summaries.items():
        per = summary["per_split"]
        lines.append(
            f"| {method} | {summary['average']['mean']:.4f} | "
            f"{per['external_jiang']['mean']:.4f} | "
            f"{per['time_dependent']['mean']:.4f} |"
        )
    lines += [
        "",
        "| External comparison | Delta | 95% CI | raw p | Holm p |",
        "|:--|--:|:--|--:|--:|",
    ]
    for name, value in external_comparisons.items():
        lines.append(
            f"| {name} | {value['mean_difference']:+.4f} | "
            f"{value['ci95'][0]:+.4f} to {value['ci95'][1]:+.4f} | "
            f"{value['p']:.4g} | {value['p_holm']:.4g} |"
        )
    lines += [
        "",
        "| External chain bootstrap | Delta | 95% CI | p |",
        "|:--|--:|:--|--:|",
    ]
    for name, value in external_bootstrap.items():
        lines.append(
            f"| {name} | {value['observed_delta']:+.4f} | "
            f"{value['ci95'][0]:+.4f} to {value['ci95'][1]:+.4f} | "
            f"{value['p_two_sided']:.4g} |"
        )
    path = ROOT / "results/nature_candidates/HYBRID_RESULTS.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
