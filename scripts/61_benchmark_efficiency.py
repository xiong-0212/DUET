from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "duet_model"))
sys.path.insert(0, str(ROOT / "src" / "grassp_model"))

from grassp_model.RNABP import HybridRNABindingSiteModel  # noqa: E402
from rgcn_model import build_model  # noqa: E402


SPLITS = ["TE18", "TL12", "JL10"]
REPEATS = 5


def load_checkpoint(relative: str) -> dict[str, Any]:
    return torch.load(ROOT / relative, map_location="cpu", weights_only=False)


def parameter_count(state_dict: dict[str, torch.Tensor]) -> int:
    return sum(
        tensor.numel()
        for tensor in state_dict.values()
        if hasattr(tensor, "numel")
    )


def build_graph_model(relative: str, graphs: dict[str, Any]) -> torch.nn.Module:
    checkpoint = load_checkpoint(relative)
    config = dict(checkpoint["config"]["model"])
    config["in_dim"] = int(graphs["graphs"]["TE18"][0].x.size(1))
    config["num_relations"] = int(checkpoint["num_relations"])
    model = build_model(config, int(checkpoint["num_relations"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def build_grassp_model(relative: str) -> tuple[torch.nn.Module, dict[str, Any], int]:
    checkpoint = load_checkpoint(relative)
    config = dict(checkpoint.get("config", {}).get("model", {}))
    model = HybridRNABindingSiteModel(
        rna_dim=640,
        ss_dim=4,
        hidden=int(config.get("hidden", 86)),
        dropout=float(config.get("dropout", 0.6)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint, parameter_count(checkpoint["state_dict"])


def forward_graph_model(
    model: torch.nn.Module,
    graphs: list[Any],
    edge_weight: bool,
) -> None:
    with torch.inference_mode():
        for graph in graphs:
            batch = torch.zeros(graph.x.size(0), dtype=torch.long)
            logits = model(
                graph.x,
                graph.edge_index,
                graph.edge_type,
                batch,
                edge_weight=(
                    graph.edge_weight
                    if edge_weight and getattr(graph, "edge_weight", None) is not None
                    else None
                ),
            )
            if isinstance(logits, tuple):
                logits = logits[0]
            if logits.numel() != graph.x.size(0):
                raise ValueError("unexpected output shape")


def forward_grassp_model(model: torch.nn.Module, graphs: list[Any]) -> None:
    with torch.inference_mode():
        for graph in graphs:
            batch = torch.zeros(graph.x.size(0), dtype=torch.long)
            logits = model(graph.x, graph.ss_emb, graph.edge_index, batch)
            if logits.numel() != graph.x.size(0):
                raise ValueError("unexpected output shape")


def benchmark(
    fn: Any,
    graphs: list[Any],
    repeats: int = REPEATS,
) -> dict[str, float]:
    start = time.perf_counter()
    fn(graphs)
    warmup_ms = (time.perf_counter() - start) * 1000
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(graphs)
        samples.append((time.perf_counter() - start) * 1000)
    return {
        "warmup_ms": warmup_ms,
        "mean_ms": statistics.mean(samples),
        "median_ms": statistics.median(samples),
        "ms_per_chain": statistics.mean(samples) / len(graphs),
        "chains_per_second": 1000 * len(graphs) / statistics.mean(samples),
    }


def benchmark_ensemble(
    graph_model: torch.nn.Module,
    tcn_model: torch.nn.Module,
    dense_model: torch.nn.Module,
    graph_values: list[Any],
    dual_values: list[Any],
    repeats: int = REPEATS,
) -> dict[str, float]:
    def run() -> None:
        forward_graph_model(graph_model, graph_values, True)
        forward_graph_model(tcn_model, dual_values, True)
        forward_graph_model(dense_model, dual_values, True)

    start = time.perf_counter()
    run()
    warmup_ms = (time.perf_counter() - start) * 1000
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        samples.append((time.perf_counter() - start) * 1000)
    return {
        "warmup_ms": warmup_ms,
        "mean_ms": statistics.mean(samples),
        "median_ms": statistics.median(samples),
        "ms_per_chain": statistics.mean(samples) / len(graph_values),
        "chains_per_second": 1000 * len(graph_values) / statistics.mean(samples),
    }


def main() -> int:
    torch.set_num_threads(1)
    shared_graphs = {
        "graph": torch.load(
            ROOT / "data/processed/graph_large_p80_cv5.pt",
            map_location="cpu",
            weights_only=False,
        ),
        "dual": torch.load(
            ROOT / "data/processed/dual_large_p80_cv5.pt",
            map_location="cpu",
            weights_only=False,
        ),
        "grassp": torch.load(
            ROOT / "data/processed/grassp_rnafm_large_p80_cv5.pt",
            map_location="cpu",
            weights_only=False,
        ),
    }
    ids = sorted(
        {
            graph.rna_id
            for split in SPLITS
            for graph in shared_graphs["graph"]["graphs"][split]
        }
    )
    graph_by_id = {
        graph.rna_id: graph
        for split in SPLITS
        for graph in shared_graphs["graph"]["graphs"][split]
    }
    dual_by_id = {
        graph.rna_id: graph
        for split in SPLITS
        for graph in shared_graphs["dual"]["graphs"][split]
    }
    grassp_by_id = {
        graph.rna_id: graph
        for split in SPLITS
        for graph in shared_graphs["grassp"]["graphs"][split]
    }
    if not all(
        set(ids) == set(mapping)
        for mapping in (graph_by_id, dual_by_id, grassp_by_id)
    ):
        raise ValueError("shared benchmark chain identifiers do not match")

    graph_model = build_graph_model(
        "checkpoints/duet/large_duet_graph_final_s42_seed42.pt",
        shared_graphs["graph"],
    )
    tcn_model = build_graph_model(
        "checkpoints/duet/large_duet_tcn_final_s42_seed42.pt",
        shared_graphs["dual"],
    )
    dense_model = build_graph_model(
        "checkpoints/duet/large_duet_dense_final_s42_seed42.pt",
        shared_graphs["dual"],
    )
    grassp_model, grassp_checkpoint, grassp_parameters = build_grassp_model(
        "checkpoints/large/grassp_rnafm/seed42.pt"
    )

    graph_checkpoint = load_checkpoint(
        "checkpoints/duet/large_duet_graph_final_s42_seed42.pt"
    )
    tcn_checkpoint = load_checkpoint(
        "checkpoints/duet/large_duet_tcn_final_s42_seed42.pt"
    )
    dense_checkpoint = load_checkpoint(
        "checkpoints/duet/large_duet_dense_final_s42_seed42.pt"
    )

    graph_list = [graph_by_id[chain_id] for chain_id in ids]
    dual_list = [dual_by_id[chain_id] for chain_id in ids]
    grassp_list = [grassp_by_id[chain_id] for chain_id in ids]

    graph_latency = benchmark(
        lambda values: forward_graph_model(graph_model, values, True),
        graph_list,
    )
    tcn_latency = benchmark(
        lambda values: forward_graph_model(tcn_model, values, True),
        dual_list,
    )
    dense_latency = benchmark(
        lambda values: forward_graph_model(dense_model, values, True),
        dual_list,
    )
    grassp_latency = benchmark(
        lambda values: forward_grassp_model(grassp_model, values),
        grassp_list,
    )

    ensemble_latency = benchmark_ensemble(
        graph_model,
        tcn_model,
        dense_model,
        graph_list,
        dual_list,
    )
    parameter_counts = {
        "DUET graph": parameter_count(graph_checkpoint["state_dict"]),
        "DUET TCN": parameter_count(tcn_checkpoint["state_dict"]),
        "DUET DenseNet": parameter_count(dense_checkpoint["state_dict"]),
        "DUET ensemble": sum(
            parameter_count(checkpoint["state_dict"])
            for checkpoint in (graph_checkpoint, tcn_checkpoint, dense_checkpoint)
        ),
        "GRASSP RNA-FM": grassp_parameters,
    }
    payload = {
        "device": "cpu",
        "torch_threads": 1,
        "shared_chains": len(ids),
        "splits": SPLITS,
        "repeats": REPEATS,
        "scope": (
            "Downstream model forward from precomputed frozen-language-model "
            "features and graph tensors. This excludes language-model embedding "
            "extraction, RNAfold and GRASSP 3D graph construction."
        ),
        "parameter_counts": parameter_counts,
        "latency": {
            "DUET graph": graph_latency,
            "DUET TCN": tcn_latency,
            "DUET DenseNet": dense_latency,
            "DUET ensemble": ensemble_latency,
            "GRASSP RNA-FM": grassp_latency,
        },
    }
    output = ROOT / "results/efficiency/efficiency.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Downstream inference cost",
        "",
        f"Device: CPU with {torch.get_num_threads()} thread.",
        f"Shared benchmark chains: {len(ids)}.",
        f"Repeats: {REPEATS} after one warmup.",
        "",
        "The measurement starts from precomputed frozen-language-model features and graph tensors. "
        "It excludes language-model embedding extraction, RNAfold and GRASSP graph construction.",
        "",
        "| Model | Parameters | Mean ms | ms / chain | Chains / s |",
        "|:--|--:|--:|--:|--:|",
    ]
    for name, latency in payload["latency"].items():
        lines.append(
            f"| {name} | {parameter_counts[name]:,} | "
            f"{latency['mean_ms']:.2f} | {latency['ms_per_chain']:.2f} | "
            f"{latency['chains_per_second']:.2f} |"
        )
    (ROOT / "results/efficiency/EFFICIENCY.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    macro_lines = [
        f"\\newcommand{{\\EffChains}}{{{len(ids)}}}",
        f"\\newcommand{{\\EffRepeats}}{{{REPEATS}}}",
    ]
    for name, macro in [
        ("DUET graph", "EffDuetGraph"),
        ("DUET TCN", "EffDuetTcn"),
        ("DUET DenseNet", "EffDuetDense"),
        ("DUET ensemble", "EffDuetEns"),
        ("GRASSP RNA-FM", "EffGrassp"),
    ]:
        latency = payload["latency"][name]
        macro_lines.extend(
            [
                f"\\newcommand{{\\{macro}Params}}{{{parameter_counts[name]:,}}}",
                f"\\newcommand{{\\{macro}MsPerChain}}{{{latency['ms_per_chain']:.2f}}}",
            ]
        )
    (
        ROOT
        / "paper1"
        / "bioinformatics_version"
        / "numbers_efficiency.tex"
    ).write_text("\n".join(macro_lines) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
