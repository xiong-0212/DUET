from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper1" / "benchmark_audit_version"


def load(relative: str) -> dict[str, Any]:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def f(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def signed(value: float, digits: int = 3) -> str:
    return f"{value:+.{digits}f}"


def pvalue(value: float) -> str:
    if value < 0.001:
        exponent = int(math.floor(math.log10(value)))
        mantissa = value / (10**exponent)
        return f"{mantissa:.1f}\\times10^{{{exponent}}}"
    return f"{value:.4f}"


def pvalue_table(value: float) -> str:
    text = pvalue(value)
    return text if "\\times" not in text else f"${text}$"


def tex_escape(value: str) -> str:
    return value.replace("_", r"\_")


def macro_name(name: str) -> str:
    for source, target in [
        ("3D", "ThreeD"),
        ("SS3D", "SSThreeD"),
        ("80", "Eighty"),
        ("160", "OneSixty"),
        ("290", "TwoNinety"),
        ("TE18", "TEEighteen"),
        ("TL12", "TLTwelve"),
        ("JL10", "JLTen"),
        ("RB9", "RBNine"),
        ("F1", "FOne"),
    ]:
        name = name.replace(source, target)
    return name


def macros(values: dict[str, str]) -> str:
    return "\n".join(
        f"\\newcommand{{\\{macro_name(name)}}}{{{value}}}"
        for name, value in values.items()
    ) + "\n"


def summary(
    data: dict[str, Any],
    method: str,
    metric: str = "MCC",
    *,
    average: bool = True,
) -> dict[str, Any]:
    node = data[method]["average"] if average else data[method]
    return node[metric] if metric in node else node


def add_mcc_summary(
    values: dict[str, str],
    prefix: str,
    record: dict[str, Any],
    *,
    digits: int = 3,
) -> None:
    average = record["average"]
    values[f"{prefix}MCC"] = f(average["mean"], digits)
    values[f"{prefix}MCCSD"] = f(average["sd"], digits)


def add_metric(
    values: dict[str, str],
    prefix: str,
    record: dict[str, Any],
    *,
    digits: int = 3,
) -> None:
    values[f"{prefix}MCC"] = f(record["MCC"]["mean"], digits)
    values[f"{prefix}MCCSD"] = f(record["MCC"]["sd"], digits)
    values[f"{prefix}AUC"] = f(record["AUC"]["mean"], digits)
    values[f"{prefix}AUPRC"] = f(record["AUPRC"]["mean"], digits)
    values[f"{prefix}F1"] = f(record["F1"]["mean"], digits)
    values[f"{prefix}Precision"] = f(record["Precision"]["mean"], digits)
    values[f"{prefix}Recall"] = f(record["Recall"]["mean"], digits)
    values[f"{prefix}GMean"] = f(record["GMean"]["mean"], digits)


def add_comparison(
    values: dict[str, str],
    prefix: str,
    record: dict[str, Any],
    *,
    holm: bool = True,
) -> None:
    values[f"{prefix}Delta"] = signed(record["mean_difference"])
    values[f"{prefix}DeltaAbs"] = f(abs(record["mean_difference"]))
    values[f"{prefix}Lo"] = signed(record["ci95"][0])
    values[f"{prefix}Hi"] = signed(record["ci95"][1])
    values[f"{prefix}P"] = pvalue(record["p"])
    values[f"{prefix}PHolm"] = pvalue(record.get("p_holm", record["p"]))
    values[f"{prefix}Better"] = str(record.get("seeds_first_better", 0))
    values[f"{prefix}N"] = str(record.get("n", 0))


def duplicate_audit(manifest: dict[str, Any]) -> dict[str, int]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in manifest["splits"]["pool"]:
        groups.setdefault(record["sequence_sha256"], []).append(record)
    duplicate_groups = [records for records in groups.values() if len(records) > 1]

    extra_records = sum(len(records) - 1 for records in duplicate_groups)
    label_identical_groups = 0
    label_identical_extra = 0
    label_variable_groups = 0
    label_variable_extra = 0
    nonmodal_extra = 0
    for records in duplicate_groups:
        labels = {record["labels"] for record in records}
        if len(labels) == 1:
            label_identical_groups += 1
            label_identical_extra += len(records) - 1
        else:
            label_variable_groups += 1
            label_variable_extra += len(records) - 1
            modal = Counter(record["labels"] for record in records).most_common(1)[0][0]
            nonmodal_extra += len(records) - Counter(
                record["labels"] for record in records
            )[modal]
    return {
        "groups": len(duplicate_groups),
        "extra_records": extra_records,
        "label_identical_groups": label_identical_groups,
        "label_identical_extra": label_identical_extra,
        "label_variable_groups": label_variable_groups,
        "label_variable_extra": label_variable_extra,
        "nonmodal_extra": nonmodal_extra,
    }


def cross_test_duplicate_labels(root: Path) -> dict[str, int]:
    records: list[tuple[str, str, str, str]] = []
    for split in ["TE18", "TL12", "JL10", "RB9"]:
        path = root / "data" / "raw" / "cobra" / split / f"{split}-bindingsite.txt"
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
        i = 0
        while i < len(lines):
            if not lines[i].startswith(">"):
                i += 1
                continue
            identifier = lines[i][1:].strip()
            j = i + 1
            while j < len(lines) and not lines[j].startswith(">"):
                j += 1
            fields = [field for field in lines[i + 1 : j] if field]
            records.append((split, identifier, fields[0], "".join(fields[1:])))
            i = j

    by_sequence: dict[str, list[tuple[str, str, str]]] = {}
    for split, identifier, sequence, labels in records:
        by_sequence.setdefault(sequence, []).append((split, identifier, labels))

    removed_ids = {"2tob_A", "4f8u_B", "1nem_A", "1q8n_A", "2gdi_X"}
    identical = 0
    different = 0
    for entries in by_sequence.values():
        if not any(identifier in removed_ids for _, identifier, _ in entries):
            continue
        if len({labels for _, _, labels in entries}) == 1:
            identical += 1
        else:
            different += 1
    return {"identical": identical, "different": different}


def main() -> int:
    analysis = load("results/large_protocol/analysis.json")
    structure = load("results/large_protocol/structure_ensembles.json")
    audit = load("results/large_protocol/large_p80_cv5_audit.json")
    leakage = load("data/clean/manifests/leakage_p80_keep_redundancy.json")
    all_metrics = load("results/followup/all_metric_stats/all_metrics.json")
    shuffled = load("results/followup/shuffled3d/analysis.json")
    size_curve = load("results/followup/size_curve/size_curve.json")
    repeated_cv = load("results/followup/repeated_cv/analysis.json")
    grasp_grid = load("results/followup/grasp_grid/analysis.json")
    duplicate = load("results/followup/duplicate_weighting/analysis.json")
    pool_duplicate = duplicate_audit(load("data/clean/manifests/large_p80_cv5.json"))
    cross_test_duplicate = cross_test_duplicate_labels(ROOT)

    internal = analysis["internal"]["summaries"]
    external = analysis["external"]["summaries"]
    primary = analysis["internal"]["families"]["primary_4split"]
    structure_family = analysis["internal"]["families"]["structure_3split"]
    crossed_family = analysis["internal"]["families"]["crossed_controls_3split"]
    structure_ens = structure["comparisons"]
    external_cmp = analysis["external"]["comparisons"]

    values: dict[str, str] = {
        "LgIdentityThreshold": "80",
        "LgContactDistance": "4",
        "LgLengthRatio": "0.8",
        "LgNeutralThreshold": "0.5",
        "LgSizeSmall": "80",
        "LgSizeMid": "160",
        "LgSizeFull": "290",
        "LgGridConfigs": "24",
        "LgBootstrapReplicates": "1,000",
        "LgPyTorchVersion": "2.5.1",
        "LgPyGVersion": "2.6.1",
        "LgGpuModel": "RTX 3060",
        "LgFoldPosMin": str(min(audit["fold_positive_residues"])),
        "LgFoldPosMax": str(max(audit["fold_positive_residues"])),
        "LgRawTrainChains": str(audit["raw_inventory"]["splits"]["train"]["kept"]),
        "LgRawValChains": str(audit["raw_inventory"]["splits"]["val"]["kept"]),
        "LgRawPoolRecords": str(audit["raw_pool_records"]),
        "LgPoolRecords": str(audit["retained_pool_records"]),
        "LgRemovedForTestHomology": str(leakage["removed_counts"]["homology_to_test"]),
        "LgRemovedTrainHomology": str(leakage["removed_by_split"]["train"]["homology_to_test"]),
        "LgRemovedValHomology": str(leakage["removed_by_split"]["val"]["homology_to_test"]),
        "LgRemovedTrainValDuplicates": str(
            leakage["removed_by_split"]["train"]["exact_sequence_overlap_with_validation"]
        ),
        "LgUniqueSequences": str(audit["retained_unique_sequences"]),
        "LgExactDuplicates": str(audit["retained_exact_duplicate_records"]),
        "LgDuplicateGroups": str(pool_duplicate["groups"]),
        "LgDuplicateLabelIdenticalGroups": str(
            pool_duplicate["label_identical_groups"]
        ),
        "LgDuplicateLabelIdenticalExtra": str(
            pool_duplicate["label_identical_extra"]
        ),
        "LgDuplicateLabelVariableGroups": str(pool_duplicate["label_variable_groups"]),
        "LgDuplicateLabelVariableExtra": str(pool_duplicate["label_variable_extra"]),
        "LgDuplicateNonModalExtra": str(pool_duplicate["nonmodal_extra"]),
        "LgComponents": str(audit["cluster_count"]),
        "LgSingletonComponents": str(audit["singleton_clusters"]),
        "LgLargestComponent": str(audit["largest_cluster"]),
        "LgFoldCount": str(len(audit["fold_sizes"])),
        "LgFoldSize": str(audit["fold_sizes"][0]),
        "LgTestChains": "44",
        "LgTEChains": "17",
        "LgTLChains": "12",
        "LgJLChains": "10",
        "LgRBChains": "5",
        "LgTestChainsWithHomolog": "20",
        "LgTestDuplicatesRemoved": str(
            leakage["removed_counts"]["exact_sequence_duplicate_across_test_sets"]
        ),
        "LgTestDuplicateSameLabel": str(cross_test_duplicate["identical"]),
        "LgTestDuplicateDifferentLabel": str(cross_test_duplicate["different"]),
        "LgSharedChains": "39",
        "LgExtJiangChains": "2",
        "LgExtJiangResidues": "97",
        "LgExtTimeChains": "11",
        "LgExtTimeResidues": "885",
        "LgExtHariChains": "6",
        "LgExtHariResidues": "1010",
        "LgSeedCount": str(len(analysis["protocol"]["seeds"])),
        "LgRepeatCVSeeds": "5",
    }

    for method, tag in [
        ("cobra", "Cobra"),
        ("duet_graph", "DuetGraph"),
        ("duet_tcn", "DuetTcn"),
        ("duet_dense", "DuetDense"),
        ("duet_ensemble", "DuetEns"),
        ("graph_seq3d", "Seq3D"),
        ("graph_seqss3d", "SeqSS3D"),
        ("graph_seq3d_ensemble", "Seq3DEns"),
        ("graph_seqss3d_ensemble", "SeqSS3DEns"),
        ("graph_seq3d_shuffle", "Seq3DShuffle"),
        ("grassp_ernie", "GrasspErnie"),
        ("grassp_rnafm", "GrasspRnafm"),
        ("rgcn_ernie", "RgcnErnie"),
    ]:
        selected = load(f"results/large_protocol/cv/{method}/selected.json")
        values[f"LgEpoch{tag}"] = str(selected["selected_epoch"])
        values[f"LgThreshold{tag}"] = f(selected["threshold"], 2)

    for name, tag in [
        ("cobra", "Cobra"),
        ("duet_graph", "DuetGraph"),
        ("duet_tcn", "DuetTcn"),
        ("duet_dense", "DuetDense"),
        ("duet_ensemble", "DuetEns"),
        ("graph_seq3d", "Seq3D"),
        ("graph_seqss3d", "SeqSS3D"),
        ("grassp_ernie", "GrasspErnie"),
        ("grassp_rnafm", "GrasspRnafm"),
        ("rgcn_ernie", "RgcnErnie"),
    ]:
        add_mcc_summary(values, "Lg" + tag, internal[name])

    for split in ["TE18", "TL12", "JL10", "RB9"]:
        for method, tag in [
            ("cobra", "Cobra"),
            ("duet_ensemble", "Duet"),
            ("duet_graph", "Graph"),
            ("duet_tcn", "Tcn"),
            ("duet_dense", "Dense"),
        ]:
            record = internal[method]["per_split"][split]
            values[f"Lg{tag}{split}MCC"] = f(record["mean"])
            values[f"Lg{tag}{split}SD"] = f(record["sd"])

    add_comparison(values, "LgEnsCobra", primary["duet_ensemble_vs_cobra"])
    add_comparison(values, "LgGraphCobra", primary["duet_graph_vs_cobra"])
    add_comparison(values, "LgTcnCobra", primary["duet_tcn_vs_cobra"])
    add_comparison(values, "LgDenseCobra", primary["duet_dense_vs_cobra"])
    add_comparison(values, "LgEnsGraph", primary["duet_ensemble_vs_duet_graph"])

    for name, tag in [
        ("graph_seq3d_vs_duet_graph", "Real3DVsDuetGraph"),
        ("graph_seqss3d_vs_graph_seq3d", "SeqSS3DVsSeq3D"),
        ("grassp_rnafm_vs_duet_ensemble", "GrasspVsDuet"),
        ("grassp_ernie_vs_duet_ensemble", "GrasspErnieVsDuet"),
    ]:
        add_comparison(values, "Lg" + tag, structure_family[name])

    for name, tag in [
        ("grassp_ernie_vs_grassp_rnafm", "CrossGrassp"),
        ("grassp_ernie_vs_rgcn_ernie", "GrasspVsRgcn"),
        ("grassp_rnafm_vs_graph_seq3d", "GrasspVsReal3D"),
        ("rgcn_ernie_vs_graph_seq3d", "RgcnVsReal3D"),
    ]:
        add_comparison(values, "Lg" + tag, crossed_family[name])

    for name, tag in [
        ("duet_ensemble", "StructDuetEns"),
        ("duet_graph", "StructDuetGraph"),
        ("graph_seq3d", "StructSeq3D"),
        ("graph_seqss3d", "StructSeqSS3D"),
        ("graph_seq3d_ensemble", "StructSeq3DEns"),
        ("graph_seqss3d_ensemble", "StructSeqSS3DEns"),
        ("grassp_rnafm", "StructGrasspRnafm"),
        ("cobra", "StructCobra"),
    ]:
        record = structure["summaries"][name]
        add_mcc_summary(values, "Lg" + tag, record)

    for name, tag in [
        ("graph_seq3d_ensemble_vs_cobra", "Seq3DEnsCobra"),
        ("graph_seq3d_ensemble_vs_duet_ensemble", "Seq3DEnsDuet"),
        ("graph_seq3d_ensemble_vs_graph_seq3d", "Seq3DEnsGraph"),
        ("graph_seq3d_ensemble_vs_grassp_rnafm", "Seq3DEnsGrassp"),
        ("graph_seqss3d_ensemble_vs_duet_ensemble", "SeqSS3DEnsDuet"),
        ("graph_seqss3d_ensemble_vs_cobra", "SeqSS3DEnsCobra"),
    ]:
        add_comparison(values, "Lg" + tag, structure_ens[name])

    for name, tag in [
        ("cobra", "Cobra"),
        ("duet_graph", "DuetGraph"),
        ("duet_tcn", "DuetTcn"),
        ("duet_dense", "DuetDense"),
        ("duet_ensemble", "DuetEns"),
        ("graph_seq3d", "Seq3D"),
        ("graph_seqss3d", "SeqSS3D"),
        ("grassp_ernie", "GrasspErnie"),
        ("grassp_rnafm", "GrasspRnafm"),
        ("rgcn_ernie", "RgcnErnie"),
    ]:
        add_mcc_summary(values, "LgExt" + tag, external[name])

    for name, tag in [
        ("graph_seq3d_ensemble", "Seq3DEns"),
        ("graph_seqss3d_ensemble", "SeqSS3DEns"),
    ]:
        add_mcc_summary(
            values, "LgExt" + tag, structure["external_summaries"][name]
        )

    add_comparison(values, "LgExtEnsCobra", external_cmp["duet_ensemble_vs_cobra"])
    add_comparison(values, "LgExtGrasspDuet", external_cmp["grassp_rnafm_vs_duet_ensemble"])
    add_comparison(values, "LgExtGrasspCobra", external_cmp["grassp_rnafm_vs_cobra"])

    for size in ["80", "160", "290"]:
        for method, tag in [
            ("cobra", "Cobra"),
            ("duet_ensemble", "Duet"),
            ("duet_graph", "Graph"),
            ("graph_seq3d", "Seq3D"),
            ("graph_seq3d_ensemble", "Seq3DEns"),
            ("grassp_rnafm", "Grassp"),
        ]:
            record = size_curve["summaries"][size][method]["MCC"]
            values[f"LgSize{size}{tag}"] = f(record["mean"])
            values[f"LgSize{size}{tag}SD"] = f(record["sd"])

    for size in ["160", "290"]:
        for method, tag in [
            ("cobra", "Cobra"),
            ("duet_ensemble", "Duet"),
            ("graph_seq3d", "Seq3D"),
            ("grassp_rnafm", "Grassp"),
        ]:
            record = size_curve["comparisons"]["MCC"][f"{size}/{method}"]
            values[f"LgSize{size}{tag}Delta"] = signed(record["mean_difference"])
            values[f"LgSize{size}{tag}PHolm"] = pvalue(record["p_holm"])

    for partition, tag in [("101", "A"), ("102", "B"), ("103", "C")]:
        record = repeated_cv["comparisons"][partition]["MCC"]["duet_ensemble_vs_cobra"]
        values[f"LgCv{tag}Delta"] = signed(record["mean_difference"])
        values[f"LgCv{tag}PHolm"] = pvalue(record["p_holm"])
        values[f"LgCv{tag}Better"] = str(record["seeds_first_better"])

    for encoder, tag in [("ernie", "Ernie"), ("rnafm", "Rnafm")]:
        best = grasp_grid["selections"][encoder]["best"]
        record = grasp_grid["comparisons"]["MCC"][f"grassp_{encoder}_vs_duet"]
        values[f"LgGrid{tag}OOF"] = f(best["oof_threshold_score"])
        values[f"LgGrid{tag}Final"] = f(record["first_mean"])
        values[f"LgGrid{tag}Delta"] = signed(record["mean_difference"])
        values[f"LgGrid{tag}PHolm"] = pvalue(record["p_holm"])
        values[f"LgGrid{tag}Epoch"] = str(best["selected_epoch"])
        values[f"LgGrid{tag}Threshold"] = f(best["threshold"], 2)

    for method, tag in [("duet_graph", "DuetGraph"), ("grassp_rnafm", "Grassp")]:
        record = duplicate["comparisons"][method]["MCC"]["dedup_vs_group"]
        values[f"LgDedup{tag}Delta"] = signed(record["mean_difference"])
        values[f"LgDedup{tag}PHolm"] = pvalue(record["p_holm"])
        record = duplicate["comparisons"][method]["MCC"]["uniform_vs_group"]
        values[f"LgUniform{tag}Delta"] = signed(record["mean_difference"])
        values[f"LgUniform{tag}PHolm"] = pvalue(record["p_holm"])

    shuffled_mcc = shuffled["comparisons"]["MCC"]
    for name, tag in [
        ("real3d_vs_seqss", "RealVsSeqSS"),
        ("real3d_vs_seqss3d", "RealVsFull"),
        ("shuffled_vs_real3d", "ShuffledVsReal"),
        ("shuffled_vs_cobra", "ShuffledVsCobra"),
        ("shuffled_vs_seqss", "ShuffledVsSeqSS"),
    ]:
        record = shuffled_mcc[name]
        values[f"LgShuffle{tag}Delta"] = signed(record["mean_difference"])
        values[f"LgShuffle{tag}PHolm"] = pvalue(record["p_holm"])

    shuffled_real = shuffled_mcc["shuffled_vs_real3d"]
    values["LgShuffleRealVsShuffledDelta"] = signed(
        -shuffled_real["mean_difference"]
    )
    values["LgShuffleRealVsShuffledPHolm"] = pvalue(shuffled_real["p_holm"])

    for method, tag in [
        ("cobra", "Cobra"),
        ("duet_graph", "DuetGraph"),
        ("graph_seq3d", "Seq3D"),
        ("graph_seq3d_shuffle", "Seq3DShuffle"),
        ("graph_seqss3d", "SeqSS3D"),
    ]:
        values[f"LgShuffle{tag}MCC"] = f(shuffled["summaries"][method]["MCC"]["mean"])

    all_internal = all_metrics["summaries"]["internal"]
    four_split_methods = {"cobra", "duet_graph", "duet_tcn", "duet_dense", "duet_ensemble"}
    for metric in ["MCC", "AUC", "AUPRC", "F1", "Precision", "Recall", "GMean"]:
        for family, prefix in [
            ("primary_4split", "All"),
            ("structure_3split", "AllStruct"),
        ]:
            comparisons = all_metrics["families"][family]
            comparison = (
                "duet_ensemble_vs_cobra"
                if family == "primary_4split"
                else "grassp_rnafm_vs_duet_ensemble"
            )
            record = comparisons[metric][comparison]
            values[f"Lg{prefix}{metric}Delta"] = signed(record["mean_difference"])
            values[f"Lg{prefix}{metric}PHolm"] = pvalue(record["p_holm"])

    for metric in ["MCC", "AUC", "AUPRC", "F1", "Precision", "Recall", "GMean"]:
        for method, tag in [
            ("cobra", "Cobra"),
            ("duet_ensemble", "Duet"),
            ("graph_seq3d", "Seq3D"),
            ("grassp_rnafm", "Grassp"),
        ]:
            node = (
                all_internal["four_split"]
                if method in four_split_methods
                else all_internal["three_split"]
            )
            record = node[method][metric]
            values[f"LgAll{tag}{metric}"] = f(record["mean"])
            values[f"LgAll{tag}{metric}SD"] = f(record["sd"])

    for key, tag in [
        ("primary_4split/duet_ensemble_vs_cobra", "EnsembleCobra"),
        ("structure_3split/grassp_rnafm_vs_duet_ensemble", "GrasspDuet"),
    ]:
        record = all_metrics["chain_bootstrap"][key]["metrics"]["MCC"]
        values[f"LgBoot{tag}Lo"] = signed(record["ci95"][0])
        values[f"LgBoot{tag}Hi"] = signed(record["ci95"][1])
        values[f"LgBoot{tag}P"] = pvalue(record["p_two_sided"])
        values[f"LgBoot{tag}PHolm"] = pvalue(record["p_bootstrap_holm"])

    values.update(
        {
            "LgRemovedPoolFraction": f(
                100.0 * leakage["removed_counts"]["homology_to_test"]
                / audit["raw_pool_records"],
                1,
            ),
            "LgTestHomologFraction": f(100.0 * 20 / 44, 1),
            "LgDuplicateFraction": f(100.0 * audit["retained_exact_duplicate_records"] / 290, 1),
        }
    )

    PAPER.mkdir(parents=True, exist_ok=True)
    number_path = PAPER / "numbers_large.tex"
    number_path.write_text(
        "% Generated by scripts/41_export_paper_numbers.py from checked JSON.\n"
        + macros(values),
        encoding="utf-8",
    )

    main_rows = [
        ("CoBRA-M3", "cobra"),
        ("DUET graph", "duet_graph"),
        ("DUET TCN", "duet_tcn"),
        ("DUET DenseNet", "duet_dense"),
        ("DUET ensemble", "duet_ensemble"),
        ("R-GCN seq+3D", "graph_seq3d"),
        ("R-GCN seq+ss+3D", "graph_seqss3d"),
        ("GRASSP ERNIE-RNA", "grassp_ernie"),
        ("GRASSP RNA-FM", "grassp_rnafm"),
        ("R-GCN ERNIE-RNA", "rgcn_ernie"),
    ]
    rows: list[str] = []
    for label, key in main_rows:
        node = (
            all_internal["four_split"]
            if key in four_split_methods
            else all_internal["three_split"]
        )
        rec = node[key]
        suffix = " (four sets)" if key in {"cobra", "duet_graph", "duet_tcn", "duet_dense", "duet_ensemble"} else " (three sets)"
        rows.append(
            f"{label}{suffix} & {f(rec['MCC']['mean'])} $\\pm$ {f(rec['MCC']['sd'])} & "
            f"{f(rec['AUC']['mean'])} & {f(rec['AUPRC']['mean'])} \\\\"
        )

    metric_rows: list[str] = []
    for family, label, comparison in [
        ("primary_4split", "DUET ensemble $-$ CoBRA-M3", "duet_ensemble_vs_cobra"),
        ("structure_3split", "GRASSP RNA-FM $-$ DUET ensemble", "grassp_rnafm_vs_duet_ensemble"),
        ("external_independent_2split", "External: DUET ensemble $-$ CoBRA-M3", "duet_ensemble_vs_cobra"),
        ("external_independent_2split", "External: GRASSP RNA-FM $-$ DUET ensemble", "grassp_rnafm_vs_duet_ensemble"),
    ]:
        source = all_metrics["families"][family]
        for metric in ["MCC", "AUC", "AUPRC", "F1", "Precision", "Recall", "GMean"]:
            rec = source[metric][comparison]
            delta = rec["mean_difference"]
            ci = rec["ci95"]
            p = rec.get("p_holm", rec["p"])
            metric_rows.append(
                f"{label} & {metric} & {signed(delta)} & "
                f"{signed(ci[0])} to {signed(ci[1])} & {pvalue_table(p)} \\\\"
            )

    size_rows: list[str] = []
    for label, key in [
        ("CoBRA-M3", "cobra"),
        ("DUET graph", "duet_graph"),
        ("DUET ensemble", "duet_ensemble"),
        ("R-GCN seq+3D", "graph_seq3d"),
        ("R-GCN seq+3D ensemble", "graph_seq3d_ensemble"),
        ("GRASSP RNA-FM", "grassp_rnafm"),
    ]:
        vals = [
            size_curve["summaries"][size][key]["MCC"]["mean"]
            for size in ["80", "160", "290"]
        ]
        size_rows.append(
            f"{label} & {f(vals[0])} & {f(vals[1])} & {f(vals[2])} & "
            f"{signed(vals[1] - vals[0])} & {signed(vals[2] - vals[0])} \\\\"
        )

    external_rows: list[str] = []
    for label, key in [
        ("CoBRA-M3", "cobra"),
        ("DUET ensemble", "duet_ensemble"),
        ("GRASSP RNA-FM", "grassp_rnafm"),
    ]:
        rec = external[key]
        external_rows.append(
            f"{label} & {f(rec['per_split']['external_jiang']['mean'])} & "
            f"{f(rec['per_split']['time_dependent']['mean'])} & "
            f"{f(rec['average']['mean'])} $\\pm$ {f(rec['average']['sd'])} \\\\"
        )

    shuffled_rows: list[str] = []
    for label, key in [
        ("CoBRA-M3", "cobra"),
        ("DUET graph", "duet_graph"),
        ("sequence + secondary structure + 3D", "graph_seqss3d"),
        ("shuffled 3D topology", "graph_seq3d_shuffle"),
        ("real 3D topology", "graph_seq3d"),
    ]:
        rec = shuffled["summaries"][key]["MCC"]
        shuffled_rows.append(
            f"{label} & {f(rec['mean'])} $\\pm$ {f(rec['sd'])} \\\\"
        )

    cv_rows = []
    for partition in ["101", "102", "103"]:
        rec = repeated_cv["comparisons"][partition]["MCC"]["duet_ensemble_vs_cobra"]
        cv_rows.append(
            f"{partition} & {signed(rec['mean_difference'])} & "
            f"{signed(rec['ci95'][0])} to {signed(rec['ci95'][1])} & "
            f"{pvalue_table(rec['p_holm'])} & {rec['seeds_first_better']}/{rec['n']} \\\\"
        )

    grid_rows = []
    for label, key, method in [
        ("ERNIE-RNA", "ernie", "grassp_ernie"),
        ("RNA-FM", "rnafm", "grassp_rnafm"),
    ]:
        best = grasp_grid["selections"][key]["best"]
        rec = grasp_grid["comparisons"]["MCC"][f"{method}_vs_duet"]
        grid_rows.append(
            f"{label} & lr={best['learning_rate']:g}, batch={best['batch_size']}, "
            f"h={best['hidden']}, dropout={best['dropout']:g} & "
            f"{f(best['oof_threshold_score'])} & {f(rec['first_mean'])} & "
            f"{signed(rec['mean_difference'])} & {pvalue_table(rec['p_holm'])} \\\\"
        )

    dedup_rows = []
    for label, key in [("DUET graph", "duet_graph"), ("GRASSP RNA-FM", "grassp_rnafm")]:
        for contrast, tag in [
            ("dedup_vs_group", "remove duplicates vs grouped weights"),
            ("uniform_vs_group", "uniform vs grouped weights"),
        ]:
            rec = duplicate["comparisons"][key]["MCC"][contrast]
            dedup_rows.append(
                f"{label} & {tag} & {signed(rec['mean_difference'])} & "
                f"{pvalue_table(rec['p_holm'])} \\\\"
            )

    table_path = PAPER / "generated_supplementary_tables.tex"
    table_path.write_text(
        "% Generated by scripts/41_export_paper_numbers.py. Do not edit.\n"
        "\\begin{table}[htbp]\n"
        "\\centering\\scriptsize\\setlength{\\tabcolsep}{4pt}\n"
        "\\caption{Internal performance from the ten-seed retraining under the large test-clean "
        "protocol. For each seed, each metric is first computed per benchmark and then averaged "
        "over the available benchmarks; MCC s.d. is computed across seeds. MCC, AUC and AUPRC are "
        "shown. GRASSP and its ERNIE-RNA crossed control are evaluated on the three shared "
        "benchmarks because the released RB9 assets are absent.}\n"
        "\\label{tab:s_internal_all}\n"
        "\\begin{tabular}{lccc}\n\\toprule\n"
        "Method & MCC & AUC & AUPRC \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n\n"
        "\\begin{table}[htbp]\n"
        "\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\n"
        "\\caption{All-metric paired comparisons and Holm-adjusted p values. Intervals are paired "
        "95\\% confidence intervals over ten training seeds. The internal rows use the four "
        "benchmarks or the three shared benchmarks; external rows use the two independent "
        "SMARTPocket sets.}\n"
        "\\label{tab:s_all_metrics}\n"
        "\\begin{tabular}{llccc}\n\\toprule\n"
        "Comparison & Metric & Delta & 95\\% CI & Holm p \\\\\n\\midrule\n"
        + "\n".join(metric_rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n\n"
        "\\begin{table}[htbp]\n"
        "\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\n"
        "\\caption{Fixed-composition training-size curve. Nested whole-component subsets contain "
        "80, 160 and 290 records with the same 44-chain test set and ten final seeds. Columns "
        "give MCC and the paired change from 80 records.}\n"
        "\\label{tab:s_size_curve}\n"
        "\\begin{tabular}{lccccc}\n\\toprule\n"
        "Method & 80 & 160 & 290 & $\\Delta_{160-80}$ & $\\Delta_{290-80}$ \\\\\n\\midrule\n"
        + "\n".join(size_rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n\n"
        "\\begin{table}[htbp]\n"
        "\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\n"
        "\\caption{Independent SMARTPocket validation. The HARIBOSS source-matched control is "
        "excluded from the independent mean. Each value is the mean over ten paired seeds.}\n"
        "\\label{tab:s_external}\n"
        "\\begin{tabular}{lccc}\n\\toprule\n"
        "Method & Jiang & Time-dependent & Independent mean \\\\\n\\midrule\n"
        + "\n".join(external_rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n\n"
        "\\begin{table}[htbp]\n"
        "\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\n"
        "\\caption{Mechanism control for three-dimensional topology. All graph models use RNA-FM "
        "features and the same R-GCN. The shuffled graph preserves degree while rewiring endpoints. "
        "MCC is averaged over TE18, TL12 and JL10.}\n"
        "\\label{tab:s_shuffled3d}\n"
        "\\begin{tabular}{lc}\n\\toprule\n"
        "Model & MCC \\\\\n\\midrule\n"
        + "\n".join(shuffled_rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n\n"
        "\\begin{table}[htbp]\n"
        "\\centering\\scriptsize\\setlength{\\tabcolsep}{4pt}\n"
        "\\caption{Repeated cluster-stratified cross-validation. Three alternative five-fold "
        "assignments were generated with the same 80\\% homology constraint. Five final seeds were "
        "used per assignment. The comparison is DUET ensemble minus CoBRA-M3 in MCC.}\n"
        "\\label{tab:s_repeated_cv}\n"
        "\\begin{tabular}{lcccc}\n\\toprule\n"
        "Partition & Delta MCC & 95\\% CI & Holm p & Seeds better \\\\\n\\midrule\n"
        + "\n".join(cv_rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n\n"
        "\\begin{table}[htbp]\n"
        "\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\n"
        "\\caption{GRASSP hyperparameter sensitivity. All 24 author-grid configurations were "
        "screened on fold 0, and the best configuration for each encoder was evaluated on the remaining folds. Final MCC and "
        "the paired difference refer to the three shared benchmarks; a negative difference means "
        "GRASSP is below DUET.}\n"
        "\\label{tab:s_grasp_grid}\n"
        "\\begin{tabular}{llccccc}\n\\toprule\n"
        "Encoder & Selected configuration & OOF MCC & Final MCC & Delta & Holm p \\\\\n\\midrule\n"
        + "\n".join(grid_rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n\n"
        "\\begin{table}[htbp]\n"
        "\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\n"
        "\\caption{Effect of sequence-identical record retention and component weighting. Grouped weights "
        "assign total weight one to each 80\\% homology component. Uniform weights assign one to "
        "each retained record. At fixed selected epochs and thresholds, the first contrast "
        "measures the combined effect of the record set and optimization exposure; the second "
        "isolates the weighting scheme.}\n"
        "\\label{tab:s_duplicate_weighting}\n"
        "\\begin{tabular}{llcc}\n\\toprule\n"
        "Model & Contrast & Delta MCC & Holm p \\\\\n\\midrule\n"
        + "\n".join(dedup_rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
        encoding="utf-8",
    )

    print(number_path)
    print(table_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
