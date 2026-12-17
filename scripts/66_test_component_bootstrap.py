from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEEDS = [42, 0, 1, 2, 3, 7, 11, 13, 17, 23]
SPLITS = ["TE18", "TL12", "JL10", "RB9"]
N_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261024

# Verified by the canonical test identity audit at 80% identity and length ratio 0.8.
TEST_COMPONENT_PAIRS = [
    ("1f1t_A", "1q8n_A"),
    ("7td7_A", "7tzr_X"),
    ("7eaf_A", "3gx2_A"),
]


def load_run(method: str, seed: int) -> dict[str, Any]:
    path = ROOT / "results" / "large_protocol" / "final" / method / f"seed{seed}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def fast_mcc(tp: int, tn: int, fp: int, fn: int) -> float:
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / denominator) if denominator else 0.0


def split_counts(
    run: dict[str, Any],
    split: str,
    chain_ids: list[str],
) -> tuple[int, int, int, int]:
    threshold = float(run["threshold"])
    tp = tn = fp = fn = 0
    for rna_id in chain_ids:
        payload = run["per_chain"][split][rna_id]
        labels = np.asarray(payload["label"], dtype=np.int8)
        predicted = np.asarray(payload["prob"], dtype=float) >= threshold
        tp += int(np.logical_and(predicted, labels == 1).sum())
        tn += int(np.logical_and(~predicted, labels == 0).sum())
        fp += int(np.logical_and(predicted, labels == 0).sum())
        fn += int(np.logical_and(~predicted, labels == 1).sum())
    return tp, tn, fp, fn


def component_map() -> dict[str, int]:
    manifest = json.loads(
        (
            ROOT / "data" / "clean" / "manifests" / "large_p80_cv5.json"
        ).read_text(encoding="utf-8")
    )
    chain_split = {
        record["rna_id"]: split
        for split in SPLITS
        for record in manifest["splits"][split]
    }
    mapping: dict[str, int] = {}
    component_id = 0
    paired: set[str] = set()
    for first, second in TEST_COMPONENT_PAIRS:
        if chain_split.get(first) is None or chain_split.get(second) is None:
            raise KeyError(f"test component pair missing: {first}, {second}")
        mapping[first] = component_id
        mapping[second] = component_id
        paired.update((first, second))
        component_id += 1
    for rna_id in chain_split:
        if rna_id not in paired:
            mapping[rna_id] = component_id
            component_id += 1
    if len(set(mapping.values())) != 41:
        raise ValueError("expected 41 test components")
    return mapping


def components_by_split(
    mapping: dict[str, int],
    splits: list[str],
) -> dict[str, list[list[str]]]:
    output: dict[str, list[list[str]]] = {}
    for split in splits:
        grouped: dict[int, list[str]] = {}
        for rna_id, component_id in mapping.items():
            if rna_id in RUNS["duet_ensemble"][0]["per_chain"][split]:
                grouped.setdefault(component_id, []).append(rna_id)
        output[split] = list(grouped.values())
    return output


def bootstrap_delta(
    components: dict[str, list[list[str]]],
    splits: list[str],
    preserve_benchmark_composition: bool,
) -> dict[str, Any]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    observed = observed_delta(splits)
    samples = []
    for _ in range(N_RESAMPLES):
        if preserve_benchmark_composition:
            selected = {}
            for split in splits:
                split_components = components[split]
                indices = rng.integers(
                    0,
                    len(split_components),
                    len(split_components),
                )
                selected[split] = [
                    rna_id
                    for index in indices
                    for rna_id in split_components[index]
                ]
        else:
            all_components = [
                (split, component)
                for split in splits
                for component in components[split]
            ]
            indices = rng.integers(0, len(all_components), len(all_components))
            selected = {split: [] for split in splits}
            for index in indices:
                split, component = all_components[index]
                selected[split].extend(component)

        seed_deltas = []
        for seed_index in range(len(SEEDS)):
            benchmark_deltas = []
            for split in splits:
                chain_ids = selected[split]
                if not chain_ids:
                    continue
                duet_counts = split_counts(
                    RUNS["duet_ensemble"][seed_index],
                    split,
                    chain_ids,
                )
                cobra_counts = split_counts(
                    RUNS["cobra"][seed_index],
                    split,
                    chain_ids,
                )
                duet_mcc = fast_mcc(*duet_counts)
                cobra_mcc = fast_mcc(*cobra_counts)
                benchmark_deltas.append(duet_mcc - cobra_mcc)
            if benchmark_deltas:
                seed_deltas.append(float(np.mean(benchmark_deltas)))
        if seed_deltas:
            samples.append(float(np.mean(seed_deltas)))

    values = np.asarray(samples, dtype=float)
    p_two_sided = 2.0 * min(
        float((values <= 0.0).mean()),
        float((values >= 0.0).mean()),
    )
    p_two_sided = max(p_two_sided, 1.0 / len(values))
    return {
        "observed_delta": observed,
        "bootstrap_mean": float(values.mean()),
        "ci95": [
            float(np.quantile(values, 0.025)),
            float(np.quantile(values, 0.975)),
        ],
        "p_two_sided": p_two_sided,
        "valid_resamples": int(len(values)),
        "n_resamples_requested": N_RESAMPLES,
        "preserve_benchmark_composition": preserve_benchmark_composition,
    }


def observed_delta(splits: list[str]) -> float:
    return float(np.mean(list(observed_benchmark_deltas(splits).values())))


def observed_benchmark_deltas(splits: list[str]) -> dict[str, float]:
    per_split: dict[str, list[float]] = {split: [] for split in splits}
    for seed_index in range(len(SEEDS)):
        for split in splits:
            chain_ids = list(
                RUNS["duet_ensemble"][seed_index]["per_chain"][split]
            )
            duet_counts = split_counts(
                RUNS["duet_ensemble"][seed_index],
                split,
                chain_ids,
            )
            cobra_counts = split_counts(
                RUNS["cobra"][seed_index],
                split,
                chain_ids,
            )
            per_split[split].append(
                fast_mcc(*duet_counts) - fast_mcc(*cobra_counts)
            )
    return {
        split: float(np.mean(values))
        for split, values in per_split.items()
    }


RUNS = {
    "duet_ensemble": [load_run("duet_ensemble", seed) for seed in SEEDS],
    "cobra": [load_run("cobra", seed) for seed in SEEDS],
}


def main() -> int:
    mapping = component_map()
    benchmark_deltas = observed_benchmark_deltas(SPLITS)
    leave_one_out = {
        split: float(
            np.mean(
                [
                    value
                    for other, value in benchmark_deltas.items()
                    if other != split
                ]
            )
        )
        for split in SPLITS
    }
    global_components = components_by_split(mapping, SPLITS)
    within_components = {
        split: [
            [rna_id for rna_id in component if rna_id in RUNS["duet_ensemble"][0]["per_chain"][split]]
            for component in [
                [rna_id for rna_id, cid in mapping.items() if cid == component_id]
                for component_id in sorted(set(mapping.values()))
            ]
            if any(rna_id in RUNS["duet_ensemble"][0]["per_chain"][split] for rna_id in component)
        ]
        for split in SPLITS
    }
    report = {
        "protocol": {
            "seeds": SEEDS,
            "splits": SPLITS,
            "identity_threshold": 0.8,
            "min_length_ratio": 0.8,
            "test_components": len(set(mapping.values())),
            "component_pairs": TEST_COMPONENT_PAIRS,
            "n_resamples": N_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "primary_estimand": "mean of benchmark MCC differences",
            "benchmark_deltas": benchmark_deltas,
            "leave_one_benchmark_out": leave_one_out,
        },
        "global_component_bootstrap": bootstrap_delta(
            global_components,
            SPLITS,
            preserve_benchmark_composition=False,
        ),
        "benchmark_stratified_component_bootstrap": bootstrap_delta(
            within_components,
            SPLITS,
            preserve_benchmark_composition=True,
        ),
    }
    output = (
        ROOT
        / "results"
        / "followup"
        / "test_component_bootstrap"
        / "analysis.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
