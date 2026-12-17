"""Recompute reviewer-requested summaries from stored per-seed predictions.

Inputs (read only):
  results/large_protocol/final/<method>/seed<seed>.json   per-chain probs and labels
  results/large_protocol/cv/<method>/seed<seed>_fold<k>.json  fold-level metrics
  results/large_protocol/external/<method>_seed<seed>.json
  results/large_protocol/smartpocket_audit.json
  results/large_protocol/large_p80_cv5_clusters.csv
  results/followup/shuffled3d/analysis.json

Output: results/followup/review_recompute/analysis.json
No model is retrained.
"""

import csv
import json
import os
import sys

import numpy as np
from scipy import stats
from sklearn.metrics import matthews_corrcoef, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "followup", "review_recompute")
os.makedirs(OUT, exist_ok=True)

SEEDS = [42, 0, 1, 2, 3, 7, 11, 13, 17, 23]
BENCH = ["TE18", "TL12", "JL10", "RB9"]
SHARED = ["TE18", "TL12", "JL10"]


def load(path):
    with open(path) as handle:
        return json.load(handle)


def final_seed(method, seed):
    return load(os.path.join(RES, "large_protocol", "final", method, "seed%d.json" % seed))


def mcc_at(pairs, thr):
    labels = np.concatenate([p[0] for p in pairs])
    probs = np.concatenate([p[1] for p in pairs])
    pred = (probs >= thr).astype(int)
    if pred.min() == pred.max() and pred.min() == labels.min():
        return 0.0
    return float(matthews_corrcoef(labels, pred))


def chain_pairs(seed_json, benchmarks):
    out = {}
    for bench in benchmarks:
        out[bench] = [
            (np.asarray(v["label"], dtype=int), np.asarray(v["prob"], dtype=float))
            for v in seed_json["per_chain"][bench].values()
        ]
    return out


def ensemble_fold_mcc(members, bench, thr):
    labels = None
    probs = []
    for member in members:
        block = member["per_chain"][bench]
        keys = sorted(block)
        if labels is None:
            labels = np.concatenate([np.asarray(block[k]["label"], dtype=int) for k in keys])
        probs.append(np.concatenate([np.asarray(block[k]["prob"], dtype=float) for k in keys]))
    prob = np.mean(probs, axis=0)
    pred = (prob >= thr).astype(int)
    if 0 < pred.sum() < len(pred):
        return float(matthews_corrcoef(labels, pred))
    return 0.0


def paired_stats(deltas):
    deltas = np.asarray(deltas, dtype=float)
    n = len(deltas)
    mean = float(deltas.mean())
    sd = float(deltas.std(ddof=1))
    se = sd / np.sqrt(n)
    half = float(stats.t.ppf(0.975, n - 1) * se)
    t, p = stats.ttest_1samp(deltas, 0.0)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci95": [mean - half, mean + half],
        "t": float(t),
        "p": float(p),
        "seeds_better": int((deltas > 0).sum()),
        "deltas": [float(d) for d in deltas],
    }


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * pvals[idx])
        running = max(running, value)
        adjusted[idx] = running
    return [float(v) for v in adjusted]


# ---------------------------------------------------------------- threshold sweep
def threshold_sweep():
    thresholds = [round(0.05 + 0.05 * i, 2) for i in range(19)]
    methods = ["duet_ensemble", "cobra"]
    curve = {m: {str(t): [] for t in thresholds} for m in methods}
    for method in methods:
        for seed in SEEDS:
            data = final_seed(method, seed)
            pairs = chain_pairs(data, BENCH)
            for thr in thresholds:
                curve[method][str(thr)].append(
                    float(np.mean([mcc_at(pairs[b], thr) for b in BENCH]))
                )
    rows = []
    for thr in thresholds:
        duet = np.asarray(curve["duet_ensemble"][str(thr)])
        cobra = np.asarray(curve["cobra"][str(thr)])
        delta = duet - cobra
        stat = paired_stats(delta)
        rows.append(
            {
                "threshold": thr,
                "duet_mcc": float(duet.mean()),
                "duet_sd": float(duet.std(ddof=1)),
                "cobra_mcc": float(cobra.mean()),
                "cobra_sd": float(cobra.std(ddof=1)),
                "delta": stat["mean"],
                "ci95": stat["ci95"],
                "p": stat["p"],
                "seeds_better": stat["seeds_better"],
            }
        )
    adjusted = holm([r["p"] for r in rows])
    for row, adj in zip(rows, adjusted):
        row["p_holm"] = adj
    return {"thresholds": thresholds, "rows": rows}


# ---------------------------------------------------------------- fold table
def fold_table():
    clusters = {}
    with open(os.path.join(RES, "large_protocol", "large_p80_cv5_clusters.csv")) as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            fold = int(row["fold"])
            entry = clusters.setdefault(fold, {"components": 0, "records": 0, "positives": 0})
            entry["components"] += 1
            entry["records"] += int(row["cluster_size"])
            entry["positives"] += int(row["positive_residues"])
    table = {}
    for method in ["cobra", "duet_graph", "duet_ensemble"]:
        per_fold = {}
        folder = os.path.join(RES, "large_protocol", "cv", method)
        for fold in range(5):
            mccs, epochs, thrs, seeds = [], [], [], []
            for name in sorted(os.listdir(folder)):
                if not name.endswith("_fold%d.json" % fold) or not name.startswith("seed"):
                    continue
                data = load(os.path.join(folder, name))
                if "test" in data:
                    mccs.append(float(np.mean([data["test"][b]["MCC"] for b in BENCH])))
                elif method == "duet_ensemble":
                    thr = float(data["threshold"])
                    members = []
                    for member in data["member_methods"]:
                        members.append(
                            load(
                                os.path.join(
                                    RES,
                                    "large_protocol",
                                    "cv",
                                    member,
                                    name,
                                )
                            )
                        )
                    mccs.append(float(np.mean([ensemble_fold_mcc(members, b, thr) for b in BENCH])))
                else:
                    thr = float(data["threshold"])
                    pairs = chain_pairs(data, BENCH)
                    mccs.append(float(np.mean([mcc_at(pairs[b], thr) for b in BENCH])))
                epochs.append(int(data["selected_epoch"]))
                thrs.append(float(data["threshold"]))
                seeds.append(int(data["seed"]))
            per_fold[fold] = {
                "seeds": sorted(seeds),
                "mcc_mean": float(np.mean(mccs)),
                "mcc_sd": float(np.std(mccs, ddof=1)) if len(mccs) > 1 else 0.0,
                "epoch_mean": float(np.mean(epochs)),
                "epoch_min": int(min(epochs)),
                "epoch_max": int(max(epochs)),
                "threshold_mean": float(np.mean(thrs)),
                "threshold_min": float(min(thrs)),
                "threshold_max": float(max(thrs)),
                **clusters[fold],
            }
        table[method] = per_fold
    return {"benchmark_mean_mcc_per_fold": table, "fold_composition": clusters}


# ---------------------------------------------------------------- external per chain
def external_per_chain():
    audit = load(os.path.join(RES, "large_protocol", "smartpocket_audit.json"))
    sets = ["external_jiang", "time_dependent"]
    methods = ["cobra", "duet_ensemble", "grassp_rnafm"]
    rows = {}
    for set_name in sets:
        chains = None
        store = {}
        for method in methods:
            per_seed_mcc = {}
            per_seed_auc = {}
            for seed in SEEDS:
                data = load(
                    os.path.join(
                        RES, "large_protocol", "external", "%s_seed%d.json" % (method, seed)
                    )
                )
                thr = float(data["threshold"])
                block = data["per_chain"][set_name]
                chains = sorted(block)
                for chain, value in block.items():
                    labels = np.asarray(value["label"], dtype=int)
                    probs = np.asarray(value["prob"], dtype=float)
                    pred = (probs >= thr).astype(int)
                    mcc = float(matthews_corrcoef(labels, pred)) if 0 < pred.sum() < len(pred) else 0.0
                    per_seed_mcc.setdefault(chain, []).append(mcc)
                    if labels.min() != labels.max():
                        per_seed_auc.setdefault(chain, []).append(float(roc_auc_score(labels, probs)))
            store[method] = {
                "mcc": {c: float(np.mean(v)) for c, v in per_seed_mcc.items()},
                "mcc_sd": {c: float(np.std(v, ddof=1)) for c, v in per_seed_mcc.items()},
                "auc": {c: float(np.mean(v)) for c, v in per_seed_auc.items()},
            }
        audit_records = audit["splits"][set_name]["records"]
        rows[set_name] = []
        base = load(os.path.join(RES, "large_protocol", "external", "duet_ensemble_seed0.json"))
        for chain in chains:
            record = audit_records.get(chain, {})
            labels = np.asarray(base["per_chain"][set_name][chain]["label"], dtype=int)
            rows[set_name].append(
                {
                    "chain": chain,
                    "length": int(len(labels)),
                    "positives": int(labels.sum()),
                    "positive_rate": float(labels.mean()),
                    "max_identity_test": record.get("max_identity_to_canonical_tests", {}).get("identity"),
                    "max_identity_pool": record.get("max_identity_to_large_pool", {}).get("identity"),
                    "mcc": {m: store[m]["mcc"][chain] for m in methods},
                    "mcc_sd": {m: store[m]["mcc_sd"][chain] for m in methods},
                    "auc": {m: store[m]["auc"].get(chain) for m in methods},
                }
            )
    # duplicates guard
    for set_name, items in rows.items():
        seen = [item["chain"] for item in items]
        assert len(seen) == len(set(seen))
    return rows


# ---------------------------------------------------------------- external filtering
def external_filtering():
    audit = load(os.path.join(RES, "large_protocol", "smartpocket_audit.json"))
    summary = {}
    for set_name, block in audit["splits"].items():
        retained = {
            c: r
            for c, r in block["records"].items()
            if r["status"] == "retained"
        }
        removed = {
            c: r
            for c, r in block["records"].items()
            if r["status"] != "retained"
        }
        summary[set_name] = {
            "listed": block["listed"],
            "retained": block["retained"],
            "removed": block["removed"],
            "residues": block["residues"],
            "positive_residues": block["positive_residues"],
            "max_identity_test_retained": max(
                (r["max_identity_to_canonical_tests"]["identity"] for r in retained.values()),
                default=None,
            ),
            "max_identity_pool_retained": max(
                (r["max_identity_to_large_pool"]["identity"] for r in retained.values()),
                default=None,
            ),
            "removed_records": {
                c: {
                    "identity_test": r["max_identity_to_canonical_tests"]["identity"],
                    "status": r["status"],
                }
                for c, r in removed.items()
            },
        }
    return summary


# ---------------------------------------------------------------- structural controls
def structural_controls():
    data = load(os.path.join(RES, "followup", "shuffled3d", "analysis.json"))
    summaries = {}
    for method, metrics in data["summaries"].items():
        summaries[method] = {m: metrics[m] for m in ("MCC", "AUC", "AUPRC") if m in metrics}
    comparisons = {}
    for metric, block in data["comparisons"].items():
        comparisons[metric] = {
            name: {
                "delta": value["mean_difference"],
                "ci95": value["ci95"],
                "p": value["p"],
                "p_holm": value["p_holm"],
                "first_mean": value["first_mean"],
                "second_mean": value["second_mean"],
                "seeds_better": value["seeds_first_better"],
            }
            for name, value in block.items()
        }
    return {"summaries": summaries, "comparisons": comparisons}


# ---------------------------------------------------------------- test-chain pairs
def test_pairs():
    from Bio import Align

    manifest = load(os.path.join(ROOT, "data", "clean", "manifests", "large_p80_cv5.json"))
    records = {}
    for split, items in manifest["splits"].items():
        if split == "pool":
            continue
        for item in items:
            records[item["rna_id"]] = item
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -4.0
    aligner.extend_gap_score = -1.0
    pairs = [
        ("1f1t_A", "1q8n_A"),
        ("7td7_A", "7tzr_X"),
        ("7eaf_A", "3gx2_A"),
    ]
    rows = []
    for first_id, second_id in pairs:
        first = records[first_id]
        second = records[second_id]
        first_seq = first["sequence"]
        second_seq = second["sequence"]
        length_ratio = min(len(first_seq), len(second_seq)) / max(len(first_seq), len(second_seq))
        alignment = aligner.align(first_seq, second_seq)[0]
        matches = 0
        for (a_start, a_end), (b_start, b_end) in zip(alignment.aligned[0], alignment.aligned[1]):
            matches += sum(
                x == y for x, y in zip(first_seq[a_start:a_end], second_seq[b_start:b_end])
            )
        columns = int(alignment.shape[1])
        first_labels = first["labels"]
        second_labels = second["labels"]
        comparable = 0
        concordant = 0
        for (a_start, a_end), (b_start, b_end) in zip(alignment.aligned[0], alignment.aligned[1]):
            for offset in range(a_end - a_start):
                la = first_labels[a_start + offset]
                lb = second_labels[b_start + offset]
                comparable += 1
                concordant += int(la == lb)
        rows.append(
            {
                "first": first_id,
                "second": second_id,
                "benchmark_first": first["split"],
                "benchmark_second": second["split"],
                "length_first": len(first_seq),
                "length_second": len(second_seq),
                "length_ratio": float(length_ratio),
                "identity": float(matches / columns),
                "matches": int(matches),
                "alignment_columns": columns,
                "positive_rate_first": first_labels.count("1") / len(first_labels),
                "positive_rate_second": second_labels.count("1") / len(second_labels),
                "aligned_residues": comparable,
                "concordant_residues": concordant,
                "concordance": float(concordant / comparable) if comparable else None,
                "retained": "both",
            }
        )
    return rows


def main():
    result = {
        "test_pairs": test_pairs(),
        "threshold_sweep": threshold_sweep(),
        "folds": fold_table(),
        "external_per_chain": external_per_chain(),
        "external_filtering": external_filtering(),
        "structural_controls": structural_controls(),
    }
    path = os.path.join(OUT, "analysis.json")
    with open(path, "w") as handle:
        json.dump(result, handle, indent=1)

    sweep = result["threshold_sweep"]["rows"]
    print("test pairs")
    for row in result["test_pairs"]:
        print("  ", json.dumps(row))
    print("threshold sweep")
    for row in sweep:
        print(
            "  %.2f  DUET %.3f (%.3f)  CoBRA %.3f (%.3f)  d %+0.3f [%+0.3f, %+0.3f] p %.4f holm %.4f"
            % (
                row["threshold"],
                row["duet_mcc"],
                row["duet_sd"],
                row["cobra_mcc"],
                row["cobra_sd"],
                row["delta"],
                row["ci95"][0],
                row["ci95"][1],
                row["p"],
                row["p_holm"],
            )
        )

    print("folds")
    for method, per_fold in result["folds"]["benchmark_mean_mcc_per_fold"].items():
        for fold, row in per_fold.items():
            print(
                "  %-13s fold %d  mcc %.3f (%.3f)  epoch %.1f [%d,%d]  thr %.3f [%.2f,%.2f]"
                "  chains %d  pos %d"
                % (
                    method,
                    fold,
                    row["mcc_mean"],
                    row["mcc_sd"],
                    row["epoch_mean"],
                    row["epoch_min"],
                    row["epoch_max"],
                    row["threshold_mean"],
                    row["threshold_min"],
                    row["threshold_max"],
                    row["records"],
                    row["positives"],
                )
            )

    print("external filtering")
    for set_name, row in result["external_filtering"].items():
        print("  ", set_name, json.dumps(row))

    print("external per chain")
    for set_name, items in result["external_per_chain"].items():
        for item in items:
            print(
                "   %-8s %-9s len %3d pos %3d rate %.3f idT %.2f idP %.2f  mcc duet %.3f cobra %.3f grassp %.3f"
                % (
                    set_name,
                    item["chain"],
                    item["length"],
                    item["positives"],
                    item["positive_rate"],
                    item["max_identity_test"] or 0.0,
                    item["max_identity_pool"] or 0.0,
                    item["mcc"]["duet_ensemble"],
                    item["mcc"]["cobra"],
                    item["mcc"]["grassp_rnafm"],
                )
            )

    print("structural summaries")
    for method, metrics in result["structural_controls"]["summaries"].items():
        print("  ", method, json.dumps(metrics))
    print("structural comparisons MCC")
    for name, value in result["structural_controls"]["comparisons"]["MCC"].items():
        print("  ", name, json.dumps(value))

    print("wrote", path)


if __name__ == "__main__":
    sys.exit(main())
