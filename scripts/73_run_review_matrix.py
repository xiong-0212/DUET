"""Run the mock-review training matrix.

For every new manifest the matrix runs cross-validation (seed 42), selects the epoch and
threshold, then refits the ten paired final seeds. Cobra-M3 and the three DUET towers are
trained; the ensemble is built by averaging the tower probabilities.

Results:  results/review_training/<variant>/{cv,final}
Logs:     logs/review/<variant>/
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PYTHON = sys.executable
SEEDS = ["42", "0", "1", "2", "3", "7", "11", "13", "17", "23"]

VARIANTS = {
    "raw388": {
        "manifest": "review_raw388_cv5",
        "graph": "data/processed/graph_review_raw388_cv5.pt",
        "dual": "data/processed/dual_review_raw388_cv5.pt",
    },
    "union": {
        "manifest": "review_union_cv5",
        "graph": "data/processed/graph_review_union_cv5.pt",
        "dual": "data/processed/dual_review_union_cv5.pt",
    },
    "modal": {
        "manifest": "review_modal_cv5",
        "graph": "data/processed/graph_review_modal_cv5.pt",
        "dual": "data/processed/dual_review_modal_cv5.pt",
    },
    "size40": {
        "manifest": "review_size_40_cv5",
        "graph": "data/processed/graph_review_size_40_cv5.pt",
        "dual": "data/processed/dual_review_size_40_cv5.pt",
    },
    "size220": {
        "manifest": "review_size_220_cv5",
        "graph": "data/processed/graph_review_size_220_cv5.pt",
        "dual": "data/processed/dual_review_size_220_cv5.pt",
    },
}

METHODS = ["cobra", "duet_graph", "duet_tcn", "duet_dense"]


def paths(variant: str) -> dict[str, str]:
    return {
        "results": f"results/review_training/{variant}",
        "checkpoints": f"checkpoints/review/{variant}",
        "prefix": f"review_{variant}",
    }


def train_command(variant: str, method: str, stage: str) -> list[str]:
    spec = VARIANTS[variant]
    target = paths(variant)
    common = [
        "--manifest",
        spec["manifest"],
        "--results-root",
        target["results"],
        "--checkpoint-root",
        target["checkpoints"],
    ]
    seeds = ["42"] if stage == "cv" else SEEDS
    if method == "cobra":
        return [
            PYTHON,
            str(HERE / "22_train_large_cobra.py"),
            "--stage",
            stage,
            "--seeds",
            *seeds,
            "--epochs",
            "40",
            *common,
        ]
    return [
        PYTHON,
        str(HERE / "24_train_large_duet.py"),
        "--method",
        method,
        "--stage",
        stage,
        "--seeds",
        *seeds,
        "--epochs",
        "40",
        "--run-prefix",
        target["prefix"],
        "--graphs",
        spec["graph"] if method == "duet_graph" else spec["dual"],
        *common,
    ]


def select_command(variant: str) -> list[str]:
    target = paths(variant)
    return [
        PYTHON,
        str(HERE / "25_select_large_cv.py"),
        "--methods",
        *METHODS,
        "--seed",
        "42",
        "--results-root",
        target["results"],
    ]


def ensemble_command(variant: str, stage: str) -> list[str]:
    target = paths(variant)
    return [
        PYTHON,
        str(HERE / "29_build_large_ensemble.py"),
        "--stage",
        stage,
        "--results-root",
        target["results"],
    ]


def run_queue(commands: list[tuple[str, list[str]]], jobs: int, log_dir: Path) -> list[str]:
    queue = list(commands)
    running = []
    failures = []
    log_dir.mkdir(parents=True, exist_ok=True)
    while queue or running:
        while queue and len(running) < jobs:
            tag, command = queue.pop(0)
            log_path = log_dir / f"{tag}.log"
            log = log_path.open("w", encoding="utf-8")
            process = subprocess.Popen(
                command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
            )
            running.append((process, tag, time.time(), log))
            print(f"[start] {tag}", flush=True)
        for index, (process, tag, started, log) in enumerate(list(running)):
            code = process.poll()
            if code is None:
                continue
            running.pop(index)
            log.close()
            elapsed = (time.time() - started) / 60
            if code:
                failures.append(tag)
                print(f"[fail ] {tag} ({elapsed:.1f} min)", flush=True)
            else:
                print(f"[done ] {tag} ({elapsed:.1f} min)", flush=True)
            break
        time.sleep(2)
    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--stage", choices=["cv", "final", "all"], default="all")
    args = parser.parse_args()
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    failures = []
    for variant in args.variants:
        log_dir = ROOT / "logs" / "review" / variant
        if args.stage in {"cv", "all"}:
            commands = [
                (f"cv_{method}", train_command(variant, method, "cv"))
                for method in METHODS
            ]
            failures += run_queue(commands, args.jobs, log_dir)
            if failures:
                print(f"CV failures: {failures}", file=sys.stderr)
                return 1
            select = subprocess.run(select_command(variant), cwd=ROOT)
            if select.returncode:
                print(f"[fail ] select {variant}", file=sys.stderr)
                return 1
            ensemble = subprocess.run(ensemble_command(variant, "cv"), cwd=ROOT)
            if ensemble.returncode:
                print(f"[fail ] ensemble-cv {variant}", file=sys.stderr)
                return 1
        if args.stage in {"final", "all"}:
            commands = [
                (f"final_{method}", train_command(variant, method, "final"))
                for method in METHODS
            ]
            failures += run_queue(commands, args.jobs, log_dir)
            if failures:
                print(f"Final failures: {failures}", file=sys.stderr)
                return 1
            ensemble = subprocess.run(ensemble_command(variant, "final"), cwd=ROOT)
            if ensemble.returncode:
                print(f"[fail ] ensemble-final {variant}", file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
