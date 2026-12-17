"""Materialize graph tensors for the mock-review manifests.

Outputs under data/processed:
  graph_review_raw388_cv5.pt / dual_review_raw388_cv5.pt
  graph_review_union_cv5.pt  / dual_review_union_cv5.pt
  graph_review_modal_cv5.pt  / dual_review_modal_cv5.pt
  graph_review_size_40_cv5.pt / dual_review_size_40_cv5.pt
  graph_review_size_220_cv5.pt / dual_review_size_220_cv5.pt

Raw-pool and size subsets reuse the cached per-record graphs; label variants reuse the
base tensors and replace only the target vector. No language model is re-run.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

from duet_clean.large_protocol import load_large_manifest  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
BASE_GRAPH = PROCESSED / "graph_large_p80_cv5.pt"
BASE_DUAL = PROCESSED / "dual_large_p80_cv5.pt"
SPLITS = ["TE18", "TL12", "JL10", "RB9", "pool"]


def load_module():
    spec = importlib.util.spec_from_file_location(
        "materialize_large", HERE / "21_materialize_large_graphs.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(name: str, payload: dict[str, Any]) -> None:
    path = PROCESSED / name
    torch.save(payload, path)
    print(f"[save] {path.relative_to(ROOT)} pool={len(payload['graphs']['pool'])}")


def relabel_pool(payload: dict[str, Any], manifest: dict[str, Any], name: str) -> None:
    labels = {item["rna_id"]: item["labels"] for item in manifest["splits"]["pool"]}
    replaced = 0
    for graph in payload["graphs"]["pool"]:
        text = labels[graph.rna_id]
        target = torch.tensor([int(value) for value in text], dtype=graph.y.dtype)
        if target.numel() != graph.y.numel():
            raise ValueError(f"{graph.rna_id}: label length mismatch")
        graph.y = target.view(-1, 1) if graph.y.dim() == 2 else target
        replaced += 1
    payload["clean_manifest"] = manifest["name"]
    payload["manifest_sha256"] = manifest["manifest_sha256"]
    print(f"[relabel] {name}: {replaced} pool graphs")


def subset_pool(payload: dict[str, Any], manifest: dict[str, Any], name: str) -> None:
    by_id = {graph.rna_id: graph for graph in payload["graphs"]["pool"]}
    ordered = [by_id[item["rna_id"]] for item in manifest["splits"]["pool"]]
    payload["graphs"]["pool"] = ordered
    payload["clean_manifest"] = manifest["name"]
    payload["manifest_sha256"] = manifest["manifest_sha256"]
    print(f"[subset] {name}: {len(ordered)} pool graphs")


def build_raw(module) -> None:
    records, manifest = load_large_manifest("review_raw388_cv5")
    rnafm_source = torch.load(
        PROCESSED / "graphs_seq_ss_raw_source.pt", map_location="cpu", weights_only=False
    )
    dual_source = torch.load(
        PROCESSED / "graphs_dual_raw_source.pt", map_location="cpu", weights_only=False
    )
    rnafm = module._selected_splits(records, module._graph_index(rnafm_source))
    dual = module._selected_splits(records, module._graph_index(dual_source))
    for name, payload, source, dim in (
        ("graph_review_raw388_cv5.pt", rnafm, rnafm_source, 640),
        ("dual_review_raw388_cv5.pt", dual, dual_source, 1920),
    ):
        out = {
            **source,
            "graphs": payload,
            "in_dim": dim,
            "clean_manifest": manifest["name"],
            "manifest_sha256": manifest["manifest_sha256"],
        }
        save(name, out)


def main() -> int:
    module = load_module()
    base_graph = torch.load(BASE_GRAPH, map_location="cpu", weights_only=False)
    base_dual = torch.load(BASE_DUAL, map_location="cpu", weights_only=False)

    build_raw(module)

    for tag, name in (
        ("union", "review_union_cv5"),
        ("modal", "review_modal_cv5"),
    ):
        _, manifest = load_large_manifest(name)
        graph = torch.load(BASE_GRAPH, map_location="cpu", weights_only=False)
        dual = torch.load(BASE_DUAL, map_location="cpu", weights_only=False)
        relabel_pool(graph, manifest, f"graph_review_{tag}")
        relabel_pool(dual, manifest, f"dual_review_{tag}")
        save(f"graph_review_{tag}_cv5.pt", graph)
        save(f"dual_review_{tag}_cv5.pt", dual)

    for size in (40, 220):
        name = f"review_size_{size}_cv5"
        _, manifest = load_large_manifest(name)
        graph = torch.load(BASE_GRAPH, map_location="cpu", weights_only=False)
        dual = torch.load(BASE_DUAL, map_location="cpu", weights_only=False)
        subset_pool(graph, manifest, f"graph_review_size_{size}")
        subset_pool(dual, manifest, f"dual_review_size_{size}")
        save(f"graph_review_size_{size}_cv5.pt", graph)
        save(f"dual_review_size_{size}_cv5.pt", dual)

    report = {
        "manifests": ["review_raw388_cv5", "review_union_cv5", "review_modal_cv5",
                       "review_size_40_cv5", "review_size_220_cv5"],
        "assets": sorted(p.name for p in PROCESSED.glob("*_review_*_cv5.pt")),
    }
    path = ROOT / "results" / "review_training" / "asset_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("wrote", path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
