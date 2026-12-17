"""Build the manifests required by the mock-review experiments.

Outputs (data/clean/manifests):
  review_raw388_cv5     raw train+validation pool, no test de-leak (counterfactual)
  review_union_cv5      test-clean pool with per-sequence union labels
  review_modal_cv5      test-clean pool with per-sequence modal labels
  review_size_40_cv5    nested subset of the 80-record tier
  review_size_220_cv5   160-record tier plus additional components

No model is trained here. The canonical 44-chain test set is inherited unchanged.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

from duet_clean.followup_data import _manifest_hash, assign_clusters_balanced  # noqa: E402
from duet_clean.followup_data import select_cluster_subset  # noqa: E402
from duet_clean.identity import IdentityEngine  # noqa: E402
from duet_clean.io import load_config, load_raw_dataset  # noqa: E402
from duet_clean.large_protocol import assign_clusters, connected_components  # noqa: E402
from duet_clean.models import Record  # noqa: E402

MANIFEST_DIR = ROOT / "data" / "clean" / "manifests"
BASE = "large_p80_cv5"
TEST_SPLITS = ["TE18", "TL12", "JL10", "RB9"]
SPLIT_ORDER = TEST_SPLITS + ["pool"]


def load_manifest(name: str) -> dict[str, Any]:
    return json.loads((MANIFEST_DIR / f"{name}.json").read_text(encoding="utf-8"))


def write_manifest(payload: dict[str, Any], name: str) -> Path:
    payload["name"] = name
    payload["manifest_sha256"] = _manifest_hash(payload)
    path = MANIFEST_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def finish(
    payload: dict[str, Any],
    records: list[dict[str, Any]],
    clusters: list[dict[str, Any]],
    fold_assignment: dict[int, int],
    name: str,
    purpose: str,
) -> dict[str, Any]:
    fold_ids: dict[int, list[str]] = defaultdict(list)
    for cluster in clusters:
        fold_ids[int(cluster["fold"])].append(int(cluster["cluster_id"]))
    pool_ids = [record["rna_id"] for record in records]
    folds = []
    for fold in sorted(fold_ids):
        validation_clusters = set(fold_ids[fold])
        validation_ids = sorted(
            rna_id
            for cluster in clusters
            if int(cluster["cluster_id"]) in validation_clusters
            for rna_id in cluster["rna_ids"]
        )
        folds.append(
            {
                "fold": fold,
                "validation_ids": validation_ids,
                "training_ids": sorted(set(pool_ids) - set(validation_ids)),
                "validation_cluster_ids": sorted(validation_clusters),
            }
        )
    payload["folds"] = folds
    payload["counts"] = {
        **{split: payload["counts"][split] for split in TEST_SPLITS},
        "pool": len(pool_ids),
    }
    payload["splits"] = {**payload["splits"], "pool": records}
    payload["clusters"] = clusters
    payload["policy"] = {**payload.get("policy", {}), "purpose": purpose}
    payload["audit"] = {
        **payload.get("audit", {}),
        "pool_records": len(pool_ids),
        "cluster_count": len(clusters),
        "singleton_clusters": sum(int(c["cluster_size"]) == 1 for c in clusters),
        "largest_cluster": max(int(c["cluster_size"]) for c in clusters),
        "fold_sizes": [len(fold["validation_ids"]) for fold in folds],
        "fold_positive_residues": [
            sum(
                next(r for r in records if r["rna_id"] == rna_id)["labels"].count("1")
                for rna_id in fold["validation_ids"]
            )
            for fold in folds
        ],
    }
    return payload


def build_records(record_dicts: list[dict[str, Any]]) -> list[Record]:
    return [Record.from_dict(item) for item in record_dicts]


def raw_counterfactual(base: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    data, _ = load_raw_dataset(config["data_dir"], TEST_SPLITS, int(config["max_len"]))
    raw_by_id = {record.rna_id: record for record in data["train"] + data["val"]}
    base_pool = base["splits"]["pool"]
    removed = [
        item["rna_id"]
        for item in base["removed"]
        if item.get("reason") == "homology_to_canonical_test"
    ]
    missing = [rna_id for rna_id in removed if rna_id not in raw_by_id]
    if missing:
        raise KeyError(f"{len(missing)} removed records absent from the raw release: {missing[:5]}")
    ordered = [item["rna_id"] for item in base_pool] + sorted(removed)
    records = [raw_by_id[rna_id] for rna_id in ordered]
    if len(records) != len(ordered):
        raise ValueError("duplicate rna_id in the raw pool")
    engine = IdentityEngine.from_config(config)
    clusters_idx = connected_components(records, 0.8, engine)
    folds_idx = assign_clusters(records, clusters_idx, 5)
    fold_of = {}
    for fold, members in enumerate(folds_idx):
        for index in members:
            fold_of[index] = fold
    cluster_payload = []
    for cluster_id, members in enumerate(clusters_idx):
        sizes = len(members)
        cluster_payload.append(
            {
                "cluster_id": cluster_id,
                "cluster_size": sizes,
                "fold": fold_of[members[0]],
                "positive_residues": sum(records[i].labels.count("1") for i in members),
                "residues": sum(len(records[i].sequence) for i in members),
                "rna_ids": sorted(records[i].rna_id for i in members),
                "sampling_weight_per_record": 1.0 / sizes,
            }
        )
    payload = {
        "schema_version": 2,
        "policy": {
            "base_manifest": BASE,
            "clustering": "connected components at 80% identity",
            "cv_folds": 5,
            "fold_assignment": "whole components, greedy chain-count balance",
            "identity": "global alignment matches / alignment columns",
            "min_length_ratio": 0.8,
            "pool": "raw training plus validation records before test de-leaking",
            "sampling": "record weight = 1 / component size",
            "test_deleak": "none; counterfactual raw-pool resource",
            "threshold": 0.8,
        },
        "split_order": SPLIT_ORDER,
        "counts": {split: base["counts"][split] for split in TEST_SPLITS},
        "splits": {split: base["splits"][split] for split in TEST_SPLITS},
        "audit": {
            "raw_pool_records": len(records),
            "retained_pool_records": len(records),
            "removed_pool_records": 0,
            "retained_unique_sequences": len({record.sequence for record in records}),
            "cluster_count": len(cluster_payload),
            "singleton_clusters": sum(int(c["cluster_size"]) == 1 for c in cluster_payload),
            "largest_cluster": max(int(c["cluster_size"]) for c in cluster_payload),
            "fold_sizes": [len(members) for members in folds_idx],
            "fold_positive_residues": [
                sum(records[i].labels.count("1") for i in members) for members in folds_idx
            ],
            "best_identity_to_test": base["audit"]["best_identity_to_test"],
        },
        "removed": base["removed"],
    }
    records_json = [record.to_dict() for record in records]
    payload["counts"]["pool"] = len(records_json)
    payload["splits"]["pool"] = records_json
    payload["clusters"] = cluster_payload
    pool_ids = sorted(record.rna_id for record in records)
    folds = []
    for fold, members in enumerate(folds_idx):
        validation_ids = sorted(records[index].rna_id for index in members)
        folds.append(
            {
                "fold": fold,
                "validation_ids": validation_ids,
                "training_ids": sorted(set(pool_ids) - set(validation_ids)),
                "validation_cluster_ids": sorted(
                    cluster["cluster_id"]
                    for cluster in cluster_payload
                    if int(cluster["fold"]) == fold
                ),
            }
        )
    payload["folds"] = folds
    return payload


def relabel(base: dict[str, Any], mode: str) -> tuple[dict[str, Any], dict[str, Any]]:
    pool = [dict(item) for item in base["splits"]["pool"]]
    groups: dict[str, list[int]] = defaultdict(list)
    for index, item in enumerate(pool):
        groups[item["sequence_sha256"]].append(index)
    changed_records = 0
    changed_positions = 0
    total_positions = 0
    for indices in groups.values():
        if len(indices) < 2:
            continue
        length = len(pool[indices[0]]["labels"])
        matrix = [[int(pool[i]["labels"][pos]) for i in indices] for pos in range(length)]
        if mode == "union":
            merged = ["1" if any(row) else "0" for row in matrix]
        elif mode == "modal":
            merged = ["1" if sum(row) * 2 >= len(row) else "0" for row in matrix]
        else:
            raise ValueError(mode)
        merged_text = "".join(merged)
        for index in indices:
            total_positions += length
            changed_positions += sum(
                a != b for a, b in zip(pool[index]["labels"], merged_text)
            )
            if pool[index]["labels"] != merged_text:
                changed_records += 1
            pool[index]["labels"] = merged_text
    clusters = []
    pool_by_id = {item["rna_id"]: item for item in pool}
    for cluster in base["clusters"]:
        positive = sum(
            pool_by_id[rna_id]["labels"].count("1") for rna_id in cluster["rna_ids"]
        )
        clusters.append({**cluster, "positive_residues": positive})
    payload = {
        "schema_version": 2,
        "policy": {
            **base["policy"],
            "purpose": f"{mode} labels within sequence-identical groups",
            "label_rule": (
                "OR over records sharing a sequence"
                if mode == "union"
                else "position-wise majority over records sharing a sequence"
            ),
        },
        "split_order": SPLIT_ORDER,
        "counts": dict(base["counts"]),
        "splits": {**{split: base["splits"][split] for split in TEST_SPLITS}, "pool": pool},
        "clusters": clusters,
        "folds": base["folds"],
        "audit": {
            **base["audit"],
            "label_variant": mode,
            "relabelled_records": changed_records,
            "relabelled_positions": changed_positions,
            "relabelled_position_fraction": changed_positions / max(total_positions, 1),
        },
        "removed": base["removed"],
    }
    report = {
        "mode": mode,
        "groups": sum(len(v) > 1 for v in groups.values()),
        "relabelled_records": changed_records,
        "relabelled_positions": changed_positions,
        "positions": total_positions,
    }
    return payload, report


def subset_manifest(
    base: dict[str, Any],
    cluster_ids: list[int],
    size: int,
) -> dict[str, Any]:
    pool_by_id = {item["rna_id"]: item for item in base["splits"]["pool"]}
    clusters_by_id = {int(c["cluster_id"]): c for c in base["clusters"]}
    selected = [dict(clusters_by_id[cid]) for cid in cluster_ids]
    fold_of = assign_clusters_balanced(selected, seed=8000 + size)
    clusters = []
    for cluster in selected:
        cluster = dict(cluster)
        cluster["fold"] = fold_of[int(cluster["cluster_id"])]
        cluster["sampling_weight_per_record"] = 1.0 / int(cluster["cluster_size"])
        clusters.append(cluster)
    pool_ids = sorted(
        rna_id for cluster in clusters for rna_id in cluster["rna_ids"]
    )
    records = [pool_by_id[rna_id] for rna_id in pool_ids]
    payload = {
        "schema_version": 2,
        "policy": {
            "base_manifest": BASE,
            "purpose": f"fixed-composition training-size curve, nominal {size}",
            "clustering": "whole connected components inherited from base",
            "sampling": "record weight = 1 / component size",
            "fold_assignment": "balanced subset assignment",
        },
        "split_order": SPLIT_ORDER,
        "counts": {**{split: base["counts"][split] for split in TEST_SPLITS}, "pool": len(records)},
        "splits": {**{split: base["splits"][split] for split in TEST_SPLITS}, "pool": records},
        "audit": {
            "base_manifest": BASE,
            "selected_cluster_count": len(clusters),
            "pool_records": len(records),
            "pool_unique_sequences": len({r["sequence"] for r in records}),
        },
    }
    return finish(
        payload,
        records,
        clusters,
        fold_of,
        f"review_size_{size}_cv5",
        f"fixed-composition training-size curve, nominal {size}",
    )


def main() -> int:
    config = load_config("configs/protocol.json")
    base = load_manifest(BASE)
    reports: dict[str, Any] = {}

    raw = raw_counterfactual(base, config)
    path = write_manifest(raw, "review_raw388_cv5")
    reports["raw388"] = {
        "path": str(path.relative_to(ROOT)),
        "pool": raw["counts"]["pool"],
        "clusters": raw["audit"]["cluster_count"],
        "fold_sizes": raw["audit"]["fold_sizes"],
        "fold_positive": raw["audit"]["fold_positive_residues"],
    }
    print("[raw388]", json.dumps(reports["raw388"], indent=1))

    for mode in ("union", "modal"):
        payload, report = relabel(base, mode)
        path = write_manifest(payload, f"review_{mode}_cv5")
        reports[mode] = {**report, "path": str(path.relative_to(ROOT))}
        print(f"[{mode}]", json.dumps(reports[mode], indent=1))

    size80 = load_manifest("followup_size_80_cv5")
    clusters = {int(c["cluster_id"]): c for c in base["clusters"]}
    first_ids = [int(c["cluster_id"]) for c in size80["clusters"]]
    first_clusters = {cid: clusters[cid] for cid in first_ids}
    full_positive = sum(int(c["positive_residues"]) for c in clusters.values())
    full_count = len(base["splits"]["pool"])
    target40 = int(round(full_positive * 40 / full_count))
    ids40 = select_cluster_subset(first_ids, first_clusters, 40, target40, k_best=16)
    manifest40 = subset_manifest(base, ids40, 40)
    path40 = write_manifest(manifest40, "review_size_40_cv5")
    reports["size_40"] = {
        "path": str(path40.relative_to(ROOT)),
        "pool": manifest40["counts"]["pool"],
        "fold_sizes": manifest40["audit"]["fold_sizes"],
        "fold_positive": manifest40["audit"]["fold_positive_residues"],
    }
    print("[size40]", json.dumps(reports["size_40"], indent=1))

    size160 = load_manifest("followup_size_160_cv5")
    ids160 = [int(c["cluster_id"]) for c in size160["clusters"]]
    remaining = [cid for cid in clusters if cid not in set(ids160)]
    positive160 = sum(int(clusters[cid]["positive_residues"]) for cid in ids160)
    target_extra = int(round(full_positive * 60 / full_count))
    extra_ids = select_cluster_subset(
        remaining,
        {cid: clusters[cid] for cid in remaining},
        60,
        target_extra,
        k_best=16,
    )
    ids220 = sorted(set(ids160) | set(extra_ids))
    manifest220 = subset_manifest(base, ids220, 220)
    path220 = write_manifest(manifest220, "review_size_220_cv5")
    reports["size_220"] = {
        "path": str(path220.relative_to(ROOT)),
        "pool": manifest220["counts"]["pool"],
        "fold_sizes": manifest220["audit"]["fold_sizes"],
        "fold_positive": manifest220["audit"]["fold_positive_residues"],
        "positive_160_tier": positive160,
    }
    print("[size220]", json.dumps(reports["size_220"], indent=1))

    output = ROOT / "results" / "review_training" / "manifest_reports.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(reports, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("wrote", output.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
