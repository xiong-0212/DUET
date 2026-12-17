"""Five-point training-resource curve for the mock-review response."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "results" / "review_training" / "analysis.json"
TARGET = ROOT / "paper1" / "nature_version" / "figures" / "Fig6_resource_curve.pdf"

COLORS = {"duet_ensemble": "#1b7f79", "cobra": "#b5651d"}
LABELS = {"duet_ensemble": "DUET ensemble", "cobra": "CoBRA-M3"}


def main() -> int:
    data = json.loads(ANALYSIS.read_text(encoding="utf-8"))
    values = data["resource_curve"]["values"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1.05, 1]})
    ax = axes[0]
    positions = None
    for method in ("cobra", "duet_ensemble"):
        sizes = sorted(int(size) for size in values[method])
        positions = np.arange(len(sizes))
        means, intervals = [], []
        for size in sizes:
            vector = np.asarray(values[method][str(size)]["MCC"], dtype=float)
            half = stats.t.ppf(0.975, len(vector) - 1) * vector.std(ddof=1) / np.sqrt(len(vector))
            means.append(vector.mean())
            intervals.append(half)
        ax.errorbar(
            positions,
            means,
            yerr=intervals,
            marker="o",
            ms=4,
            lw=1.4,
            capsize=2.5,
            color=COLORS[method],
            label=LABELS[method],
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(["40", "80", "160", "220", "290"])
    ax.set_xlabel("Training records")
    ax.set_ylabel("MCC (four-benchmark mean)")
    ax.set_ylim(0.05, 0.27)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("a  Resource curve", loc="left", fontsize=9, fontweight="bold")

    ax = axes[1]
    sizes = sorted(int(size) for size in values["duet_ensemble"])
    positions = np.arange(len(sizes))
    deltas, intervals = [], []
    for size in sizes:
        a = np.asarray(values["duet_ensemble"][str(size)]["MCC"], dtype=float)
        b = np.asarray(values["cobra"][str(size)]["MCC"], dtype=float)
        delta = a - b
        half = stats.t.ppf(0.975, len(delta) - 1) * delta.std(ddof=1) / np.sqrt(len(delta))
        deltas.append(delta.mean())
        intervals.append(half)
    fit = data["resource_curve"]["interaction"]["delta_on_log_size"]
    log_sizes = np.log(sizes)
    grid_log = np.linspace(log_sizes.min(), log_sizes.max(), 100)
    grid_pos = (grid_log - log_sizes.min()) / (log_sizes.max() - log_sizes.min()) * (len(sizes) - 1)
    ax.errorbar(
        positions,
        deltas,
        yerr=intervals,
        marker="o",
        ms=4,
        lw=1.4,
        capsize=2.5,
        color=COLORS["duet_ensemble"],
        label="DUET $-$ CoBRA-M3",
    )
    ax.plot(
        grid_pos,
        fit["intercept"] + fit["slope"] * grid_log,
        ls="--",
        lw=1.0,
        color="#444444",
        label=f"slope {fit['slope']:+.3f} per log unit (p={fit['p']:.3f})",
    )
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xticks(positions)
    ax.set_xticklabels(["40", "80", "160", "220", "290"])
    ax.set_xlabel("Training records")
    ax.set_ylabel("Same-seed MCC difference")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("b  Model contrast", loc="left", fontsize=9, fontweight="bold")

    fig.tight_layout()
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(TARGET, bbox_inches="tight")
    fig.savefig(TARGET.with_suffix(".png"), dpi=200, bbox_inches="tight")
    print("wrote", TARGET.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
