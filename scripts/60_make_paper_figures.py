from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper1" / "benchmark_audit_version"
FIGURES = PAPER / "figures"


def load(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def style_axis(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(width=0.8, length=3, labelsize=8)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.11,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def save(fig: plt.Figure, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for suffix in [".pdf", ".png"]:
        fig.savefig(
            FIGURES / f"{stem}{suffix}",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def figure_design(audit: dict, leakage: dict) -> None:
    fig = plt.figure(figsize=(12.2, 4.15), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 0.92, 1.02])

    ax = fig.add_subplot(gs[0, 0])
    panel_label(ax, "a")
    ax.set_axis_off()
    boxes = [
        (0.01, 0.65, "Raw pool\n388 records"),
        (0.36, 0.65, "Remove test\nhomologs: -98"),
        (0.71, 0.65, "Test-clean pool\n290 records"),
        (0.01, 0.16, "Exact duplicates\nkept: 110"),
        (0.36, 0.16, "Unique sequences\n180"),
        (0.71, 0.16, "Homology clusters\n115"),
    ]
    colors = ["#e8eef2", "#f3d7bd", "#d7ebe7", "#edf2f4", "#edf2f4", "#dce8f4"]
    for x, y, text in boxes:
        patch = FancyBboxPatch(
            (x, y),
            0.28,
            0.20,
            boxstyle="round,pad=0.010,rounding_size=0.02",
            facecolor=colors[boxes.index((x, y, text))],
            edgecolor="#6d7f8b",
            linewidth=0.8,
        )
        patch.set_clip_on(False)
        ax.add_patch(patch)
        ax.text(x + 0.14, y + 0.10, text, ha="center", va="center", fontsize=8.5)
    for y in [0.75, 0.26]:
        for x in [0.30, 0.65]:
            ax.annotate(
                "",
                xy=(x + 0.045, y),
                xytext=(x + 0.005, y),
                arrowprops=dict(arrowstyle="->", lw=0.9, color="#455964"),
            )
    ax.text(
        0.5,
        -0.04,
        "Only test overlap is removed; internal redundancy is retained\n"
        "and controlled by clustering, weights and grouped CV.",
        ha="center",
        va="top",
        fontsize=8,
        color="#30454f",
    )
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.12, 0.92)

    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "b")
    labels = ["Test chains\nwith >=80%\nhomolog", "Train records\nremoved", "Validation\nrecords removed"]
    values = [
        leakage["removed_counts"]["homology_to_test"],
        leakage["removed_by_split"]["train"]["homology_to_test"],
        leakage["removed_by_split"]["val"]["homology_to_test"],
    ]
    bars = ax.bar(
        np.arange(2),
        [20, 98],
        color=["#2c7fb8", "#d97841"],
        width=0.58,
        linewidth=0,
    )
    ax.set_xticks(np.arange(2), ["20 / 44\ntest chains", "98 / 388\ntraining records"])
    ax.set_ylabel("Count", fontsize=8)
    ax.set_ylim(0, 130)
    for bar, value in zip(bars, [20, 98]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 3,
            f"{value}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.text(
        0.5,
        0.94,
        "86 train + 12 validation",
        transform=ax.transAxes,
        ha="center",
        fontsize=8,
        color="#7a452b",
    )
    style_axis(ax)

    ax = fig.add_subplot(gs[0, 2])
    panel_label(ax, "c")
    folds = np.arange(1, len(audit["fold_sizes"]) + 1)
    chain_sizes = np.array(audit["fold_sizes"])
    positives = np.array(audit["fold_positive_residues"])
    ax.bar(folds, chain_sizes, color="#b9cbd5", width=0.62, label="chains")
    ax.set_ylim(0, 72)
    ax.set_xticks(folds)
    ax.set_xlabel("homology-aware fold", fontsize=8)
    ax.set_ylabel("Validation chains", fontsize=8)
    style_axis(ax)
    ax2 = ax.twinx()
    ax2.plot(
        folds,
        positives,
        color="#147d75",
        marker="o",
        lw=1.5,
        ms=4,
        label="positive residues",
    )
    ax2.set_ylabel("Positive residues", fontsize=8, color="#147d75")
    ax2.tick_params(axis="y", colors="#147d75", labelsize=8, width=0.8, length=3)
    ax2.spines[["top"]].set_visible(False)
    ax2.spines["right"].set_linewidth(0.8)
    ax2.set_ylim(0, max(positives) * 1.15)
    y_min = positives.min()
    for x, y in zip(folds, positives):
        if y == y_min:
            x_offset, y_offset, horizontal, vertical = 0, -11, "center", "top"
        elif x == folds[1]:
            x_offset, y_offset, horizontal, vertical = 0, 10, "center", "bottom"
        elif x == folds[2]:
            x_offset, y_offset, horizontal, vertical = 0, 12, "center", "bottom"
        elif x == folds[3]:
            x_offset, y_offset, horizontal, vertical = 0, -12, "center", "top"
        else:
            x_offset, y_offset, horizontal, vertical = 0, 10, "center", "bottom"
        ax2.annotate(
            str(y),
            xy=(x, y),
            xytext=(x_offset, y_offset),
            textcoords="offset points",
            ha=horizontal,
            va=vertical,
            fontsize=7,
            color="#147d75",
            zorder=6,
        )

    save(fig, "Fig2_evaluation_design")


def figure_main(analysis: dict, structure: dict) -> None:
    internal = analysis["internal"]["summaries"]
    fig = plt.figure(figsize=(11.4, 3.6), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 0.9])

    ax = fig.add_subplot(gs[0, 0])
    panel_label(ax, "a")
    methods = [
        ("cobra", "CoBRA"),
        ("duet_graph", "Graph"),
        ("duet_tcn", "TCN"),
        ("duet_dense", "Dense"),
        ("duet_ensemble", "DUET"),
        ("graph_seq3d", "3D graph"),
        ("grassp_rnafm", "GRASSP"),
    ]
    labels = [x[1] for x in methods]
    means = [internal[key]["average"]["mean"] for key, _ in methods]
    sds = [internal[key]["average"]["sd"] for key, _ in methods]
    colors = ["#7f8c8d", "#2c7fb8", "#63a9d8", "#df7b3d", "#147d75", "#6b5ca5", "#c8a23a"]
    x = np.arange(len(methods))
    ax.bar(x, means, yerr=sds, capsize=2.5, color=colors, width=0.68, linewidth=0)
    ax.set_xticks(x, labels, rotation=38, ha="right")
    ax.set_ylabel("MCC", fontsize=8)
    ax.set_ylim(0, 0.31)
    ax.axvline(4.5, color="#b4bcc2", lw=0.7, ls=":")
    ax.text(2, 0.285, "four benchmarks", ha="center", fontsize=7, color="#50616b")
    ax.text(5.5, 0.285, "three shared benchmarks", ha="center", fontsize=7, color="#50616b")
    style_axis(ax)

    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "b")
    comps = [
        ("DUET - CoBRA", analysis["internal"]["families"]["primary_4split"]["duet_ensemble_vs_cobra"]),
        ("Graph - CoBRA", analysis["internal"]["families"]["primary_4split"]["duet_graph_vs_cobra"]),
        ("TCN - CoBRA", analysis["internal"]["families"]["primary_4split"]["duet_tcn_vs_cobra"]),
        ("Dense - CoBRA", analysis["internal"]["families"]["primary_4split"]["duet_dense_vs_cobra"]),
        ("GRASSP - DUET", analysis["internal"]["families"]["structure_3split"]["grassp_rnafm_vs_duet_ensemble"]),
    ]
    y = np.arange(len(comps))[::-1]
    for yy, (label, rec) in zip(y, comps):
        color = "#147d75" if rec["mean_difference"] > 0 else "#b4563b"
        ax.plot(rec["ci95"], [yy, yy], color=color, lw=1.6)
        ax.plot(rec["mean_difference"], yy, "o", color=color, ms=4)
        p = rec.get("p_holm", 0)
        ptext = "p<0.001" if p < 0.001 else f"p={p:.3f}"
        ax.text(
            rec["ci95"][1] + 0.008,
            yy,
            ptext,
            va="center",
            fontsize=7,
            color="#455964",
        )
    ax.axvline(0, color="#657780", lw=0.8)
    ax.set_yticks(y, [x[0] for x in comps])
    ax.set_xlabel(r"$\Delta$ MCC", fontsize=8)
    ax.set_xlim(-0.06, 0.13)
    style_axis(ax)

    ax = fig.add_subplot(gs[0, 2])
    panel_label(ax, "c")
    splits = ["TE18", "TL12", "JL10", "RB9"]
    cobra = [internal["cobra"]["per_split"][s]["mean"] for s in splits]
    duet = [internal["duet_ensemble"]["per_split"][s]["mean"] for s in splits]
    x = np.arange(len(splits))
    ax.bar(x - 0.18, cobra, width=0.34, color="#7f8c8d", label="CoBRA")
    ax.bar(x + 0.18, duet, width=0.34, color="#147d75", label="DUET")
    ax.set_xticks(x, splits)
    ax.set_ylabel("MCC", fontsize=8)
    ax.set_ylim(0, 0.34)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    style_axis(ax)

    save(fig, "Fig3_main_results")


def figure_structure_external(
    shuffled: dict,
    size_curve: dict,
    analysis: dict,
    structure: dict,
) -> None:
    fig = plt.figure(figsize=(11.4, 3.5), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.0])

    ax = fig.add_subplot(gs[0, 0])
    panel_label(ax, "a")
    labels = ["CoBRA", "no 3D", "shuffled\n3D", "real 3D"]
    keys = ["cobra", "graph_seqss3d", "graph_seq3d_shuffle", "graph_seq3d"]
    means = [shuffled["summaries"][k]["MCC"]["mean"] for k in keys]
    sds = [shuffled["summaries"][k]["MCC"]["sd"] for k in keys]
    colors = ["#7f8c8d", "#a9b9c4", "#d69b6b", "#6b5ca5"]
    ax.bar(np.arange(4), means, yerr=sds, capsize=2.5, color=colors, width=0.66, linewidth=0)
    ax.set_xticks(np.arange(4), labels)
    ax.set_ylabel("MCC (three benchmarks)", fontsize=8)
    ax.set_ylim(0, 0.27)
    ax.annotate(
        "+0.037",
        xy=(3, means[3] + sds[3] + 0.008),
        xytext=(2.25, 0.25),
        fontsize=8,
        color="#4f4382",
        arrowprops=dict(arrowstyle="->", lw=0.8, color="#6b5ca5"),
    )
    style_axis(ax)

    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "b")
    sizes = [80, 160, 290]
    curves = [
        ("CoBRA", "cobra", "#7f8c8d", "o"),
        ("DUET", "duet_ensemble", "#147d75", "o"),
        ("3D graph ensemble", "graph_seq3d_ensemble", "#6b5ca5", "s"),
        ("GRASSP", "grassp_rnafm", "#c8a23a", "D"),
    ]
    for label, key, color, marker in curves:
        ys = [size_curve["summaries"][str(s)][key]["MCC"]["mean"] for s in sizes]
        yerr = [size_curve["summaries"][str(s)][key]["MCC"]["sd"] for s in sizes]
        ax.errorbar(
            sizes,
            ys,
            yerr=yerr,
            color=color,
            marker=marker,
            ms=3.5,
            lw=1.4,
            capsize=2,
            label=label,
        )
    ax.set_xticks(sizes, ["80", "160", "290"])
    ax.set_xlabel("training records", fontsize=8)
    ax.set_ylabel("MCC", fontsize=8)
    ax.set_ylim(0.07, 0.29)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    style_axis(ax)

    ax = fig.add_subplot(gs[0, 2])
    panel_label(ax, "c")
    ext = analysis["external"]["summaries"]
    labels = ["CoBRA", "3D graph", "DUET", "GRASSP"]
    keys = ["cobra", "graph_seq3d", "duet_ensemble", "grassp_rnafm"]
    means = [ext[k]["average"]["mean"] for k in keys]
    sds = [ext[k]["average"]["sd"] for k in keys]
    colors = ["#7f8c8d", "#6b5ca5", "#147d75", "#c8a23a"]
    ax.bar(np.arange(4), means, yerr=sds, capsize=2.5, color=colors, width=0.66, linewidth=0)
    ax.set_xticks(np.arange(4), labels, rotation=28, ha="right")
    ax.set_ylabel("MCC (two external sets)", fontsize=8)
    ax.set_ylim(0, 0.34)
    ax.text(
        0.98,
        0.93,
        r"GRASSP $-$ DUET: $-0.003$",
        transform=ax.transAxes,
        ha="right",
        fontsize=8,
        color="#6a5418",
    )
    style_axis(ax)

    save(fig, "Fig4_structure_and_transfer")


def main() -> int:
    audit = load("results/large_protocol/large_p80_cv5_audit.json")
    leakage = load("data/clean/manifests/leakage_p80_keep_redundancy.json")
    analysis = load("results/large_protocol/analysis.json")
    structure = load("results/large_protocol/structure_ensembles.json")
    shuffled = load("results/followup/shuffled3d/analysis.json")
    size_curve = load("results/followup/size_curve/size_curve.json")

    figure_design(audit, leakage)
    figure_main(analysis, structure)
    figure_structure_external(shuffled, size_curve, analysis, structure)

    source = {
        "design": {
            "raw_train": audit["raw_inventory"]["splits"]["train"]["kept"],
            "raw_validation": audit["raw_inventory"]["splits"]["val"]["kept"],
            "removed_for_test_homology": leakage["removed_counts"]["homology_to_test"],
            "pool_records": audit["retained_pool_records"],
            "exact_duplicates": audit["retained_exact_duplicate_records"],
            "unique_sequences": audit["retained_unique_sequences"],
            "homology_components": audit["cluster_count"],
            "fold_sizes": audit["fold_sizes"],
            "fold_positive_residues": audit["fold_positive_residues"],
        },
        "internal_mcc": {
            key: value["average"]
            for key, value in analysis["internal"]["summaries"].items()
        },
        "external_mcc": {
            key: value["average"]
            for key, value in analysis["external"]["summaries"].items()
        },
        "shuffled_mcc": {
            key: value["MCC"]
            for key, value in shuffled["summaries"].items()
        },
        "size_curve_mcc": {
            size: {
                key: value["MCC"]
                for key, value in size_curve["summaries"][size].items()
            }
            for size in ["80", "160", "290"]
        },
    }
    (PAPER / "figure_source_data.json").write_text(
        json.dumps(source, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
