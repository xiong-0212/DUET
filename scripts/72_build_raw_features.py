"""Compute the missing frozen features for the raw-pool counterfactual.

The released source tensors omit 31 raw training records that are homologous to a canonical
test chain. This script embeds those sequences with RNA-FM, builds their sequence and
secondary-structure edges from the existing RNAfold output, and writes merged source tensors:

  data/processed/graphs_seq_ss_raw_source.pt
  data/processed/graphs_dual_raw_source.pt

RiNALMo embeddings for the same records already exist in rinalmo_embeddings.pt.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
from torch_geometric.data import Data

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

RNAFM_REPO = Path(
    os.environ.get("RNAFM_REPO", str(ROOT / "external" / "RNA-FM-main"))
)
RNAFM_CKPT = Path(
    os.environ.get(
        "RNAFM_CKPT",
        str(RNAFM_REPO / "pretrained" / "RNA-FM_pretrained.pth"),
    )
)
SS_OUTPUT = Path(
    os.environ.get("SS_OUTPUT", str(ROOT / "data" / "raw" / "ss_output.tsv"))
)
BASES = {"A", "U", "C", "G"}
PAIRS = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")}


def load_manifest(name: str) -> dict:
    path = ROOT / "data" / "clean" / "manifests" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def missing_ids(pool_ids: list[str], source: dict) -> list[str]:
    present = {
        str(graph.rna_id)
        for graphs in source["graphs"].values()
        for graph in graphs
    }
    return [rna_id for rna_id in pool_ids if rna_id not in present]


def load_rna_fm(device: torch.device):
    if str(RNAFM_REPO) not in sys.path:
        sys.path.insert(0, str(RNAFM_REPO))
    import fm

    model, alphabet = fm.pretrained.rna_fm_t12(str(RNAFM_CKPT))
    model = model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, alphabet


@torch.no_grad()
def embed(records: list[dict], device: torch.device) -> dict[str, torch.Tensor]:
    model, alphabet = load_rna_fm(device)
    batch_converter = alphabet.get_batch_converter()
    output = {}
    for index, record in enumerate(records, 1):
        _, _, tokens = batch_converter([(record["rna_id"], record["sequence"])])
        tokens = tokens.to(device)
        representation = model(tokens, repr_layers=[12], return_contacts=False)[
            "representations"
        ][12]
        embedding = representation[0, 1 : len(record["sequence"]) + 1]
        if embedding.size(0) != len(record["sequence"]):
            raise ValueError(f"{record['rna_id']}: embedding length mismatch")
        output[record["rna_id"]] = embedding.float().cpu()
        if index % 10 == 0 or index == len(records):
            print(f"  embedded {index}/{len(records)}", flush=True)
    return output


def load_dot_bracket() -> dict[str, str]:
    pairs = {}
    with SS_OUTPUT.open(encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[0]:
                pairs[parts[0]] = parts[1]
    return pairs


def base_pairs(dot_bracket: str, sequence: str) -> list[tuple[int, int]]:
    stack: list[int] = []
    pairs: list[tuple[int, int]] = []
    for index, symbol in enumerate(dot_bracket):
        if symbol == "(":
            stack.append(index)
        elif symbol == ")":
            if not stack:
                raise ValueError("unbalanced dot-bracket string")
            left = stack.pop()
            pairs.append((left, index))
            if (sequence[left], sequence[index]) not in PAIRS:
                raise ValueError(
                    f"non-canonical pair {sequence[left]}{sequence[index]} at {left},{index}"
                )
    if stack:
        raise ValueError("unbalanced dot-bracket string")
    return pairs


def build_graph(record: dict, x: torch.Tensor, pairs: list[tuple[int, int]]) -> Data:
    length = len(record["sequence"])
    forward = [(i, i + 1) for i in range(length - 1)]
    backward = [(i + 1, i) for i in range(length - 1)]
    sequence_edges = forward + backward
    ss_edges = []
    for left, right in pairs:
        ss_edges.append((left, right))
        ss_edges.append((right, left))
    edge_index = torch.tensor(sequence_edges + ss_edges, dtype=torch.long).t().contiguous()
    edge_type = torch.tensor(
        [0] * len(sequence_edges) + [1] * len(ss_edges), dtype=torch.long
    )
    labels = torch.tensor([int(value) for value in record["labels"]], dtype=torch.float32)
    return Data(
        x=x,
        y=labels,
        edge_index=edge_index,
        edge_type=edge_type,
        num_nodes=length,
        num_relations=2,
        rna_id=record["rna_id"],
    )


def main() -> int:
    manifest = load_manifest("review_raw388_cv5")
    pool = manifest["splits"]["pool"]
    pool_ids = [item["rna_id"] for item in pool]
    rnafm = torch.load(
        ROOT / "data" / "processed" / "graphs_seq_ss_clean_source.pt",
        map_location="cpu",
        weights_only=False,
    )
    dual = torch.load(
        ROOT / "data" / "processed" / "graphs_dual_clean_source.pt",
        map_location="cpu",
        weights_only=False,
    )
    todo_ids = missing_ids(pool_ids, rnafm)
    if not todo_ids:
        print("nothing missing")
        return 0
    by_id = {item["rna_id"]: item for item in pool}
    todo = [by_id[rna_id] for rna_id in todo_ids]
    print(f"missing records: {len(todo)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    embeddings = embed(todo, device)
    rinalmo = torch.load(
        ROOT / "data" / "processed" / "rinalmo_embeddings.pt",
        map_location="cpu",
        weights_only=False,
    )["embeddings"]
    dot_bracket = load_dot_bracket()

    graph_splits = {split: list(graphs) for split, graphs in rnafm["graphs"].items()}
    dual_splits = {split: list(graphs) for split, graphs in dual["graphs"].items()}
    for record in todo:
        rna_id = record["rna_id"]
        sequence = record["sequence"]
        if rna_id not in dot_bracket:
            raise KeyError(f"no dot-bracket for {rna_id}")
        if len(dot_bracket[rna_id]) != len(sequence):
            raise ValueError(f"{rna_id}: dot-bracket length mismatch")
        pairs = base_pairs(dot_bracket[rna_id], sequence)
        x_rnafm = embeddings[rna_id]
        if rna_id not in rinalmo:
            raise KeyError(f"no RiNALMo embedding for {rna_id}")
        x_rinalmo = rinalmo[rna_id].float()
        x_dual = torch.cat([x_rnafm, x_rinalmo], dim=1)
        split = record["split"]
        if split not in graph_splits:
            raise KeyError(f"unknown split {split}")
        graph_splits[split].append(build_graph(record, x_rnafm, pairs))
        dual_splits[split].append(build_graph(record, x_dual, pairs))

    rnafm_out = {**rnafm, "graphs": graph_splits}
    dual_out = {
        **dual,
        "graphs": dual_splits,
        "feature_layout": {"rnafm": [0, 640], "rinalmo": [640, 1920]},
    }
    torch.save(rnafm_out, ROOT / "data" / "processed" / "graphs_seq_ss_raw_source.pt")
    torch.save(dual_out, ROOT / "data" / "processed" / "graphs_dual_raw_source.pt")
    report = {
        "added": len(todo),
        "ids": todo_ids,
        "graph_splits": {split: len(items) for split, items in graph_splits.items()},
    }
    path = ROOT / "results" / "review_training" / "raw_feature_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
