"""Post-hoc mechanism probes on frozen checkpoints.

Three analyses, no retraining:
  1. Inference-time edge occlusion for the graph tower (remove / rewire predicted-SS edges,
     remove a count-matched random set of sequence edges).
  2. Integrated gradients over node features with a deletion test (top-k versus random-k).
  3. Linear CKA between tower representations, compared with CKA between seeds of one tower.

Outputs
  results/followup/mechanism/analysis.json
  paper1/nature_version/figures/FigS_mechanism.pdf
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import matthews_corrcoef

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "duet_model"))
sys.path.insert(0, str(ROOT / "src"))

from rgcn_model import build_model  # noqa: E402

OUT = ROOT / "results" / "followup" / "mechanism"
FIG = ROOT / "paper1" / "nature_version" / "figures" / "FigS_mechanism.pdf"
GRAPH = ROOT / "data" / "processed" / "graph_large_p80_cv5.pt"
DUAL = ROOT / "data" / "processed" / "dual_large_p80_cv5.pt"
BENCH = ["TE18", "TL12", "JL10", "RB9"]
SEEDS = [42, 0, 1, 2, 3]

CONFIG = {
    "duet_graph": {
        "arch": "rgcn", "in_dim": 640, "hidden": 128, "num_layers": 2,
        "dropout": 0.4, "norm": "graph", "residual": True, "split_dim": 640,
    },
    "duet_tcn": {
        "arch": "tcn", "in_dim": 1920, "split_dim": 640, "ch": 160,
        "head_hidden": 64, "dropout": 0.4,
    },
    "duet_dense": {
        "arch": "dense", "in_dim": 1920, "split_dim": 640, "stem": 160,
        "growth": 40, "head_hidden": 64, "dropout": 0.4,
    },
}
CHECKPOINT = {
    method: ROOT / "checkpoints" / "duet" / f"large_{method}_final_s42_seed42.pt"
    for method in CONFIG
}


def load_asset(path: Path) -> dict[str, list]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return payload


def checkpoint_path(method: str, seed: int) -> Path:
    return ROOT / "checkpoints" / "duet" / f"large_{method}_final_s{seed}_seed{seed}.pt"


def build(method: str, device: torch.device):
    model = build_model(CONFIG[method], num_relations=2).to(device)
    return model


def forward(model, method: str, x, edge_index=None, edge_type=None, return_feat=False):
    if method == "duet_graph":
        return model(x, edge_index, edge_type, batch=None, return_feat=return_feat)
    return model(x, batch=None, return_feat=return_feat)


def per_chain_graphs(asset: dict) -> dict[str, dict[str, object]]:
    output = {}
    for bench in BENCH:
        output[bench] = {graph.rna_id: graph for graph in asset["graphs"][bench]}
    return output


def evaluate(model, method, chains, threshold, edge_filter=None):
    device = model_device(model)
    labels_all, probs_all, bench_scores = [], [], []
    with torch.no_grad():
        for bench in BENCH:
            labels_bench, probs_bench = [], []
            for rna_id, graph in chains[bench].items():
                graph = graph.to(device)
                edge_index, edge_type = graph.edge_index, graph.edge_type
                if edge_filter is not None:
                    edge_index, edge_type = edge_filter(edge_index, edge_type, rna_id, device)
                logit = forward(model, method, graph.x, edge_index, edge_type)
                probs = torch.sigmoid(logit).cpu().numpy()
                labels = graph.y.view(-1).cpu().numpy().astype(int)
                labels_bench.append(labels)
                probs_bench.append(probs)
            labels_bench = np.concatenate(labels_bench)
            probs_bench = np.concatenate(probs_bench)
            bench_scores.append(
                matthews_corrcoef(labels_bench, (probs_bench >= threshold).astype(int))
            )
            labels_all.append(labels_bench)
            probs_all.append(probs_bench)
    return float(np.mean(bench_scores)), np.concatenate(labels_all), np.concatenate(probs_all)


def model_device(model) -> torch.device:
    return next(model.parameters()).device


def remove_ss(edge_index, edge_type, rna_id, device):
    keep = edge_type != 1
    return edge_index[:, keep], edge_type[keep]


def remove_all(edge_index, edge_type, rna_id, device):
    return edge_index[:, :0], edge_type[:0]


def make_rewire(seed: int):
    generator = torch.Generator().manual_seed(seed)

    def rewire(edge_index, edge_type, rna_id, device):
        mask = edge_type == 1
        if not bool(mask.any()):
            return edge_index, edge_type
        ss = edge_index[:, mask]
        permutation = torch.randperm(ss.size(1), generator=generator).to(ss.device)
        new_edges = torch.stack([ss[0][permutation], ss[1]])
        rest = edge_index[:, ~mask]
        rest_type = edge_type[~mask]
        return torch.cat([rest, new_edges], dim=1), torch.cat(
            [rest_type, torch.ones(ss.size(1), dtype=edge_type.dtype, device=edge_type.device)]
        )

    return rewire


def make_random_seq_drop(seed: int):
    generator = torch.Generator().manual_seed(seed)

    def drop(edge_index, edge_type, rna_id, device):
        ss_count = int((edge_type == 1).sum())
        seq_index = torch.nonzero(edge_type == 0).view(-1)
        if ss_count == 0 or seq_index.numel() <= ss_count:
            return edge_index, edge_type
        order = torch.randperm(seq_index.numel(), generator=generator).to(seq_index.device)
        choice = seq_index[order[:ss_count]]
        keep = torch.ones(edge_type.size(0), dtype=torch.bool, device=edge_type.device)
        keep[choice] = False
        return edge_index[:, keep], edge_type[keep]

    return drop


def integrated_gradients(model, method, graph, steps=32):
    device = model_device(model)
    graph = graph.to(device)
    x = graph.x
    baseline = torch.zeros_like(x)
    total = torch.zeros_like(x)
    for alpha in np.linspace(0.0, 1.0, steps):
        xi = (baseline + alpha * (x - baseline)).detach().requires_grad_(True)
        logit = forward(model, method, xi, graph.edge_index, graph.edge_type)
        grad = torch.autograd.grad(logit.sum(), xi)[0]
        total += grad
    average = total / steps
    attribution = ((x - baseline) * average).abs().sum(dim=1)
    return attribution.detach().cpu()


def deletion_test(model, method, graph, steps=32, topk=(5, 10), draws=3):
    attribution = integrated_gradients(model, method, graph, steps)
    graph = graph.to(model_device(model))
    x = graph.x
    with torch.no_grad():
        base = torch.sigmoid(forward(model, method, x, graph.edge_index, graph.edge_type))
    positives = graph.y.view(-1).cpu().numpy().astype(int) == 1
    if positives.sum() == 0:
        return None
    result = {}
    order = torch.argsort(attribution, descending=True)
    generator = torch.Generator().manual_seed(7)
    for k in topk:
        kk = min(k, x.size(0))
        drop_x = x.clone()
        drop_x[order[:kk]] = 0.0
        with torch.no_grad():
            dropped = torch.sigmoid(
                forward(model, method, drop_x, graph.edge_index, graph.edge_type)
            )
        top_drop = float((base[positives] - dropped[positives]).mean())
        random_drops = []
        for _ in range(draws):
            choice = torch.randperm(x.size(0), generator=generator)[:kk]
            random_x = x.clone()
            random_x[choice] = 0.0
            with torch.no_grad():
                random_dropped = torch.sigmoid(
                    forward(model, method, random_x, graph.edge_index, graph.edge_type)
                )
            random_drops.append(float((base[positives] - random_dropped[positives]).mean()))
        result[f"top{k}"] = top_drop
        result[f"random{k}"] = float(np.mean(random_drops))
    return result


def linear_cka(first: torch.Tensor, second: torch.Tensor) -> float:
    first = first - first.mean(dim=0, keepdim=True)
    second = second - second.mean(dim=0, keepdim=True)
    numerator = torch.linalg.norm(first.t() @ second) ** 2
    denominator = torch.linalg.norm(first.t() @ first) * torch.linalg.norm(second.t() @ second)
    if denominator == 0:
        return 0.0
    return float((numerator / denominator).cpu())


def max_prob_change(model, method, chains) -> float:
    device = model_device(model)
    worst = 0.0
    with torch.no_grad():
        for bench in BENCH:
            for graph in chains[bench].values():
                graph = graph.to(device)
                base = torch.sigmoid(
                    forward(model, method, graph.x, graph.edge_index, graph.edge_type)
                )
                edges, edge_type = remove_ss(graph.edge_index, graph.edge_type, None, device)
                perturbed = torch.sigmoid(forward(model, method, graph.x, edges, edge_type))
                worst = max(worst, float((base - perturbed).abs().max()))
    return worst


def tower_features(model, method, chains) -> torch.Tensor:
    device = model_device(model)
    features = []
    with torch.no_grad():
        for bench in BENCH:
            for graph in chains[bench].values():
                graph = graph.to(device)
                _, feat = forward(
                    model, method, graph.x, graph.edge_index, graph.edge_type, return_feat=True
                )
                features.append(feat.cpu())
    return torch.cat(features, dim=0)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    seeds = args.seeds
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    graph_asset = load_asset(GRAPH)
    dual_asset = load_asset(DUAL)
    chains = {
        "duet_graph": per_chain_graphs(graph_asset),
        "duet_tcn": per_chain_graphs(dual_asset),
        "duet_dense": per_chain_graphs(dual_asset),
    }

    report = {"edge_occlusion": [], "attribution": [], "cka": {}}
    for seed in seeds:
        result = json.loads(
            (ROOT / "results" / "large_protocol" / "final" / "duet_graph" / f"seed{seed}.json")
            .read_text(encoding="utf-8")
        )
        threshold = float(result["threshold"])
        model = build("duet_graph", device)
        model.load_state_dict(torch.load(checkpoint_path("duet_graph", seed), map_location=device)["state_dict"])
        model.eval()
        full_mcc, _, _ = evaluate(model, "duet_graph", chains["duet_graph"], threshold)
        no_ss_mcc, _, _ = evaluate(model, "duet_graph", chains["duet_graph"], threshold, edge_filter=remove_ss)
        shuffled_mcc, _, _ = evaluate(
            model, "duet_graph", chains["duet_graph"], threshold, edge_filter=make_rewire(seed)
        )
        random_mcc, _, _ = evaluate(
            model, "duet_graph", chains["duet_graph"], threshold,
            edge_filter=make_random_seq_drop(seed),
        )
        no_edges_mcc, _, _ = evaluate(
            model, "duet_graph", chains["duet_graph"], threshold, edge_filter=remove_all
        )
        report["edge_occlusion"].append(
            {
                "seed": seed,
                "full": full_mcc,
                "no_ss": no_ss_mcc,
                "rewired_ss": shuffled_mcc,
                "random_seq": random_mcc,
                "no_edges": no_edges_mcc,
            }
        )
        control = {"seed": seed, "max_prob_change": 0.0}
        for method in ("duet_tcn", "duet_dense"):
            tower = build(method, device)
            tower.load_state_dict(
                torch.load(checkpoint_path(method, seed), map_location=device)["state_dict"]
            )
            tower.eval()
            tower_threshold = float(
                json.loads(
                    (ROOT / "results" / "large_protocol" / "final" / method / f"seed{seed}.json")
                    .read_text(encoding="utf-8")
                )["threshold"]
            )
            full_control, _, _ = evaluate(tower, method, chains[method], tower_threshold)
            no_ss_control, _, _ = evaluate(
                tower, method, chains[method], tower_threshold, edge_filter=remove_ss
            )
            control[f"{method}_full"] = full_control
            control[f"{method}_no_ss"] = no_ss_control
            control["max_prob_change"] = max(
                control["max_prob_change"], max_prob_change(tower, method, chains[method])
            )
        report.setdefault("edge_controls", []).append(control)
        deletion = {}
        for bench in BENCH:
            for graph in chains["duet_graph"][bench].values():
                single = deletion_test(model, "duet_graph", graph.to(device))
                if single is None:
                    continue
                for key, value in single.items():
                    deletion.setdefault(key, []).append(value)
        report["attribution"].append(
            {"seed": seed, **{key: float(np.mean(values)) for key, values in deletion.items()}}
        )

    cka_tower, cka_seed = [], {}
    features_by_seed = {}
    for method in ("duet_graph", "duet_tcn", "duet_dense"):
        features_by_seed[method] = {}
        for seed in seeds:
            model = build(method, device)
            model.load_state_dict(
                torch.load(checkpoint_path(method, seed), map_location=device)["state_dict"]
            )
            model.eval()
            features_by_seed[method][seed] = tower_features(model, method, chains[method])
    for seed in seeds:
        graph_feat = features_by_seed["duet_graph"][seed]
        tcn_feat = features_by_seed["duet_tcn"][seed]
        dense_feat = features_by_seed["duet_dense"][seed]
        cka_tower.append(
            {
                "seed": seed,
                "graph_tcn": linear_cka(graph_feat, tcn_feat),
                "graph_dense": linear_cka(graph_feat, dense_feat),
                "tcn_dense": linear_cka(tcn_feat, dense_feat),
            }
        )
    for method in ("duet_graph", "duet_tcn", "duet_dense"):
        values = []
        for i, first in enumerate(seeds):
            for second in seeds[i + 1 :]:
                values.append(
                    linear_cka(features_by_seed[method][first], features_by_seed[method][second])
                )
        cka_seed[method] = float(np.mean(values)) if values else 0.0
    report["cka"] = {"tower_pairs": cka_tower, "seed_pairs": cka_seed}

    summary = {
        "edge_full": float(np.mean([row["full"] for row in report["edge_occlusion"]])),
        "edge_no_ss": float(np.mean([row["no_ss"] for row in report["edge_occlusion"]])),
        "edge_rewired": float(np.mean([row["rewired_ss"] for row in report["edge_occlusion"]])),
        "edge_random_seq": float(np.mean([row["random_seq"] for row in report["edge_occlusion"]])),
        "edge_no_edges": float(np.mean([row["no_edges"] for row in report["edge_occlusion"]])),
        "control_max_prob_change": float(
            max(row["max_prob_change"] for row in report["edge_controls"])
        ),
        "control_mcc_delta": float(
            max(
                max(
                    abs(row["duet_tcn_full"] - row["duet_tcn_no_ss"]),
                    abs(row["duet_dense_full"] - row["duet_dense_no_ss"]),
                )
                for row in report["edge_controls"]
            )
        ),
        "deletion_top5": float(np.mean([row["top5"] for row in report["attribution"]])),
        "deletion_random5": float(np.mean([row["random5"] for row in report["attribution"]])),
        "deletion_top10": float(np.mean([row["top10"] for row in report["attribution"]])),
        "deletion_random10": float(np.mean([row["random10"] for row in report["attribution"]])),
        "cka_tower_graph_tcn": float(np.mean([row["graph_tcn"] for row in cka_tower])),
        "cka_tower_graph_dense": float(np.mean([row["graph_dense"] for row in cka_tower])),
        "cka_tower_tcn_dense": float(np.mean([row["tcn_dense"] for row in cka_tower])),
        "cka_seed_graph": cka_seed["duet_graph"],
        "cka_seed_tcn": cka_seed["duet_tcn"],
        "cka_seed_dense": cka_seed["duet_dense"],
    }
    report["summary"] = summary
    path = OUT / "analysis.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print("wrote", path.relative_to(ROOT))

    make_figure(report)
    return 0


def make_figure(report: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = report["summary"]
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.8))
    ax = axes[0]
    names = ["full", "no SS", "rewired SS", "random seq", "no edges"]
    values = [
        summary["edge_full"], summary["edge_no_ss"],
        summary["edge_rewired"], summary["edge_random_seq"], summary["edge_no_edges"],
    ]
    ax.bar(range(5), values, color=["#1b7f79", "#c0504d", "#e8a33d", "#7f7f7f", "#4a4a4a"])
    ax.set_xticks(range(5))
    ax.set_xticklabels(names, fontsize=6, rotation=20)
    ax.set_ylabel("MCC (four benchmarks)")
    ax.set_ylim(0.0, max(values) * 1.25)
    ax.set_title("a  Edge occlusion", loc="left", fontsize=9, fontweight="bold")

    ax = axes[1]
    positions = [0, 1]
    top = [summary["deletion_top5"], summary["deletion_top10"]]
    rand = [summary["deletion_random5"], summary["deletion_random10"]]
    ax.bar([p - 0.18 for p in positions], top, width=0.34, label="top-k", color="#1b7f79")
    ax.bar([p + 0.18 for p in positions], rand, width=0.34, label="random-k", color="#b0b0b0")
    ax.set_xticks(positions)
    ax.set_xticklabels(["k=5", "k=10"])
    ax.set_ylabel("Probability drop at positives")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("b  Attribution deletion", loc="left", fontsize=9, fontweight="bold")

    ax = axes[2]
    labels = ["graph-tcn", "graph-dense", "tcn-dense", "graph seeds", "tcn seeds", "dense seeds"]
    values = [
        summary["cka_tower_graph_tcn"], summary["cka_tower_graph_dense"],
        summary["cka_tower_tcn_dense"], summary["cka_seed_graph"],
        summary["cka_seed_tcn"], summary["cka_seed_dense"],
    ]
    colors = ["#1b7f79"] * 3 + ["#9a9a9a"] * 3
    ax.barh(range(6), values, color=colors)
    ax.set_yticks(range(6))
    ax.set_yticklabels(labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Linear CKA")
    ax.set_title("c  Representation similarity", loc="left", fontsize=9, fontweight="bold")
    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, bbox_inches="tight")
    fig.savefig(FIG.with_suffix(".png"), dpi=200, bbox_inches="tight")
    print("wrote", FIG.relative_to(ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
