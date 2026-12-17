# Handoff

## Status

The large-data protocol, crossed controls, SMARTPocket external validation,
all-metric significance analysis, training-size curve, shuffled-3D control,
repeated grouped CV, GRASSP sensitivity grid and duplicate-weighting ablation
requested by `NEXT_CHAT_PROMPT.md` and `TASK_FOR_NEXT_AGENT.md` are complete.
The large-protocol acceptance check is
`results/large_protocol/acceptance.json` (`ok: true`); the follow-up gate is
`results/followup/acceptance.json` (`ok: true`). All writes remain inside
`E:\paper\r_little\duet_clean_rebuild`; the original `duet/` tree was used
read-only.

Environment used:

- interpreter: `E:\conda_envs\xxx\python.exe`;
- Conda base: `E:\miniconda3`;
- Python 3.9.23, PyTorch 2.5.1, NumPy 1.26.4, SciPy 1.13.1;
- GPU: NVIDIA GeForce RTX 3060.

`conda run` was not used.

## Large-data protocol

Manifest: `data/clean/manifests/large_p80_cv5.json`.

- Raw train + validation records were merged before exact de-duplication;
  exact duplicates were retained.
- Pool records at or above 80% global identity to the canonical 44-chain test
  set were removed.
- The remaining pool contains 290 chains with 110 exact duplicate records.
- An 80% identity graph over the whole pool produced 115 connected components.
- Components, not individual chains, were assigned to five folds.
- Fold sizes are exactly `[58, 58, 58, 58, 58]`.
- Exhaustive cross-fold validation found zero homolog pairs at 80% identity.
- Each record receives sampling weight `1 / component_size`.
- The same fold assignment was used for every model.

Homology constraints prevent balanced positive labels: the five validation
folds contain 558, 1253, 1063, 744 and 853 positive residues. This is recorded
in the protocol audit and should be retained as a caveat.

## CV selection

Five-fold CV used seed 42. A model trained on four folds, early-stopped on the
held-out fold at threshold 0.5, and contributed its fold-best predictions to a
pooled out-of-fold threshold search. The final epoch is the median fold-best
epoch. Final models were then trained from scratch on all 290 pool chains.

GRASSP was searched for 100 epochs without early stopping because its prior
strict-split best epochs were 88-100. The completed CV selected epochs 81
(ERNIE-RNA) and 79 (RNA-FM), confirming that a short CV budget would have been
biased.

| Method | Selected epoch | Threshold |
|:--|--:|--:|
| CoBRA-M3 | 14 | 0.30 |
| DUET graph | 14 | 0.50 |
| DUET TCN | 18 | 0.50 |
| DUET DenseNet | 22 | 0.52 |
| DUET ensemble | member epochs | 0.47 |
| R-GCN seq+3D (RNA-FM) | 13 | 0.49 |
| R-GCN seq+ss+3D (RNA-FM) | 16 | 0.48 |
| GRASSP + ERNIE-RNA | 81 | 0.50 |
| GRASSP + RNA-FM | 79 | 0.49 |
| R-GCN seq+3D + ERNIE-RNA | 14 | 0.50 |

All final runs use the same ten seeds:
`42, 0, 1, 2, 3, 7, 11, 13, 17, 23`.

## Key results

Internal four-benchmark mean MCC:

- CoBRA-M3: 0.192;
- DUET graph: 0.193;
- DUET TCN: 0.208;
- DUET DenseNet: 0.213;
- DUET ensemble: 0.240.

DUET ensemble minus CoBRA-M3 is `+0.047` MCC (95% CI `+0.023` to `+0.072`;
raw paired p `0.00183`; Holm p `0.00733`; better in 10/10 seeds). At a fixed
0.5 threshold the difference is `+0.052` (Holm p `0.0102`). The graph tower
alone is not better than CoBRA (`+0.001`, Holm p `0.949`).

The ensemble beats the graph tower across seeds (`+0.047`, Holm p
`0.000473`), but the chain-level bootstrap interval crosses zero
(`-0.009` to `+0.109`, p `0.115`). The ensemble-over-graph claim should
therefore be described as seed-consistent but not robust to benchmark-chain
resampling.

True 3D edges improve the R-GCN graph tower over the sequence+secondary
structure graph: `+0.042` MCC (Holm p `0.000448`, 10/10 seeds). Adding
secondary-structure edges to the same 3D graph lowers performance by `0.032`
MCC (Holm p `0.00786`).

On the three benchmarks shared with GRASSP:

- GRASSP + RNA-FM: 0.261;
- GRASSP + ERNIE-RNA: 0.254;
- DUET ensemble: 0.227 on the same three benchmarks;
- R-GCN seq+3D + RNA-FM: 0.212;
- R-GCN seq+3D + ERNIE-RNA: 0.161.

GRASSP + RNA-FM exceeds the DUET ensemble by `+0.033` MCC on the shared
benchmarks (Holm p `0.0000669`, 10/10 seeds). The GRASSP architecture exceeds
the R-GCN graph control with the same RNA-FM encoder by `+0.048` MCC
(Holm p `0.000954`). Swapping ERNIE-RNA into GRASSP is not significantly
different from RNA-FM (`-0.006`, p `0.356`), while swapping ERNIE-RNA into
R-GCN lowers MCC by `0.051` (Holm p `0.00746`).

## SMARTPocket external validation

Independent external sets:

- `external_jiang`: 2 chains, 97 residues;
- `time_dependent`: 11 chains, 885 residues.

`hariboss_test` (6 chains, 1010 residues) is a source-matched control and is
excluded from the independent average. Jiang chain `7REX_A` is an exact
sequence duplicate of canonical test chain `TL12/7rex_A` and is removed.
One time-dependent chain (`8FB3_A`) duplicates the same sequence and is also
removed.

Independent two-set mean MCC:

- GRASSP + RNA-FM: 0.243;
- DUET ensemble: 0.246;
- graph seq+ss+3D: 0.197;
- graph seq+3D: 0.210;
- DUET graph: 0.213;
- DUET TCN: 0.216;
- DUET DenseNet: 0.200;
- CoBRA-M3: 0.137;
- GRASSP + ERNIE-RNA: 0.126;
- R-GCN + ERNIE-RNA: -0.123.

DUET ensemble exceeds CoBRA-M3 externally by `+0.109` MCC (95% CI
`+0.043` to `+0.175`; Holm p `0.01398`). GRASSP + RNA-FM is statistically
indistinguishable from the DUET ensemble (`-0.003`, Holm p `0.9523`). The
GRASSP ERNIE-RNA crossed control is below the DUET ensemble by `0.120`
(Holm p `0.002999`).

The external sets are very small, especially Jiang (2 chains). Chain-bootstrap
intervals are reported precisely to expose that uncertainty.

## Statistics

The generated analysis fixes the comparison families in advance:

- primary four-benchmark sequence-model comparisons;
- the same comparisons at threshold 0.5;
- three-benchmark structure comparisons;
- crossed encoder/architecture controls;
- two independent SMARTPocket splits.

Each family has Holm adjustment. Same-seed paired t tests and Wilcoxon tests
are reported, together with 95% CIs. Chain bootstrap keeps all ten seeds
paired and resamples benchmark chains within each split. Per-benchmark tests
are also Holm-adjusted across all comparisons and benchmarks in the family.
For the follow-up all-metric analysis, 1000 chain-bootstrap resamples were
used and Holm correction was applied within each comparison family separately
for every metric.

## Follow-up experiments

### All-metric significance

The seven-metric analysis preserves the original comparison families and
adds pairwise t/Wilcoxon tests, paired-confidence intervals, family-wise Holm
adjustment and paired chain bootstrap. For DUET ensemble minus CoBRA-M3 on
the four internal benchmarks:

- MCC `+0.0474`, Holm p `0.00733`;
- AUC `+0.0269`, Holm p `0.02805`;
- AUPRC `+0.0348`, Holm p `0.01459`;
- F1 `+0.0502`, Holm p `0.144`;
- Precision, Recall and GMean were not significant after Holm correction.

The corresponding MCC chain-bootstrap interval is `+0.0200` to `+0.0774`,
but the family-wise bootstrap Holm p is `0.05195`, just above 0.05. The
seed-level result is consistent, while the chain-level robustness criterion
is borderline and must not be described as fully resolved.

### Shuffled-3D control

The degree-preserving shuffled graph reached MCC `0.1757`, versus `0.2123`
for the real sequence+3D graph: real minus shuffled `+0.0366`, paired Holm
p `7.41e-5`. Shuffled performance was not distinguishable from the
sequence+secondary-structure graph (`-0.0046`, Holm p `1.0`), supporting a
role for real 3D topology beyond long-range edge count. The MCC chain
bootstrap was weaker (Holm p `0.164`), while F1, Recall and GMean supported
the same direction after bootstrap correction.

### Fixed-composition size curve

The nested whole-cluster subsets contain 80, 160 and 290 pool chains with the
same canonical 44-chain test set. Ten final seeds were run for every required
method and size. MCC at 80/160/290:

- CoBRA-M3: `0.098 / 0.138 / 0.192`;
- DUET ensemble: `0.105 / 0.198 / 0.240`;
- seq+3D graph: `0.105 / 0.118 / 0.212`;
- seq+3D ensemble: `0.111 / 0.198 / 0.239`;
- GRASSP + RNA-FM: `0.134 / 0.220 / 0.261`.

The full seven-metric curves, paired tests and chain bootstrap are in
`results/followup/size_curve/`. Figure QA passed panel alignment, collision
audit and the 5-pt minimum text-size check.

### Repeated cluster-stratified CV

Three independent assignments have equal 58-chain folds and positive-residue
ranges `1`, `10` and `3`, versus `695` in the original partition. Five final
seeds were used per assignment instead of ten because each assignment already
requires five CV fits and five final fits per method; this reduction is
explicit in the analysis JSON. DUET ensemble minus CoBRA-M3 MCC was:

- assignment 101: `+0.0633`, Holm p `0.1227`;
- assignment 102: `+0.0772`, Holm p `0.02361`;
- assignment 103: `-0.0078`, Holm p `0.4199`.

The direction is therefore not stable across all partitions. GRASSP + RNA-FM
also varied substantially, with selected epochs `76`, `84` and `91` and
thresholds `0.50`, `0.62` and `0.50`.

### GRASSP sensitivity

All 24 author-grid configurations were screened on fold 0 for each encoder;
the top three were confirmed on folds 1-4 and selected by pooled out-of-fold
MCC. The ten-seed winners were:

- ERNIE-RNA: `lr=1e-4`, `batch=1`, `hidden=128`, `dropout=0.3`,
  OOF MCC `0.2510`; final MCC `0.2148`;
- RNA-FM: `lr=1e-3`, `batch=16`, `hidden=128`, `dropout=0.3`,
  OOF MCC `0.2433`; final MCC `0.2083`.

On the shared three benchmarks, the tuned GRASSP models were below the DUET
ensemble by `0.0127` (Holm p `0.4185`) and `0.0192` (Holm p `0.02544`),
respectively. This overrides the earlier claim that default GRASSP + RNA-FM
is uniformly superior: the original advantage is strongly
hyperparameter-sensitive.

The earlier GRASSP batch execution had a real bug: when `batch>1`,
`_per_chain` treated the whole batch as one chain. Batch 1 was unaffected.
The function now splits predictions by per-graph length, a regression test
was added, all affected batch-16 grid results were deleted and rerun.

### Duplicate weighting

Against grouped weighting, uniform weighting changed DUET graph MCC by
`-0.0112` (Holm p `0.1979`) and GRASSP RNA-FM by `-0.0060` (Holm p
`0.3868`); neither was significant. Removing exact duplicates lowered MCC
by `0.0502` for DUET graph and `0.1422` for GRASSP RNA-FM (both Holm
p < 0.011). Under the fixed selected epochs and thresholds, exact duplicates
therefore contribute useful effective sample size rather than a simple
uniform-weight advantage.

### Ensemble ablation and same-architecture controls

No member was retrained. Stored member probabilities were averaged equally,
and each composed predictor selected its threshold from pooled out-of-fold
predictions using the primary rule.

- DUET graph + TCN: MCC `0.2238`, `-0.0158` versus the full ensemble
  (Holm p `0.0197`);
- DUET graph + dense: MCC `0.2160`, `-0.0236` (Holm p `0.0197`);
- DUET TCN + dense: MCC `0.2284`, `-0.0112` (Holm p `0.00234`).

On the three shared benchmarks, the three-input R-GCN ensemble reached MCC
`0.2195`, versus `0.2123` for R-GCN seq+3D alone (Holm p `0.223`) and
`0.2274` for DUET (`-0.0080`, Holm p `0.206`). The two-encoder GRASSP
ensemble reached MCC `0.2957`, versus `0.2607` for GRASSP RNA-FM alone
(`+0.0350`, Holm p `2.49e-5`) and `0.2274` for DUET (`+0.0682`, Holm
p `1.07e-6`). The GRASSP control uses experimental 3D coordinates and two
full model branches, so it is not matched to DUET in input or capacity.
This control shows that gains from heterogeneous-input ensembling are not
specific to DUET's three-tower design.

On the same three shared benchmarks, the two-encoder GRASSP ensemble exceeded
DUET on all seven metrics. DUET versus GRASSP ensemble: MCC `0.227 vs 0.296`
(Holm p `3.8e-6`), AUC `0.672 vs 0.697` (Holm p `1.2e-4`), AUPRC `0.494 vs
0.538` (Holm p `2.3e-5`), F1 `0.473 vs 0.529`, precision `0.503 vs 0.541`,
recall `0.458 vs 0.520` and GMean `0.587 vs 0.633`; all seven Holm p values
are below `0.05`.

For the operational comparison, GRASSP RNA-FM (single model) had higher
internal MCC and AUC than DUET, while its internal AUPRC difference did not
survive Holm correction. On the two independent external sets, MCC and AUC
did not separate the models and AUPRC favoured GRASSP RNA-FM. DUET used
`17.4x` more downstream trainable parameters and `5.0x` longer downstream
latency than the GRASSP RNA-FM head.

## Outputs

Primary human-readable output:

- `results/training/SUMMARY.md`;
- `results/large_protocol/LARGE_PROTOCOL_RESULTS.md`.
- `results/followup/FOLLOWUP_RESULTS.md`;
- `results/followup/size_curve/SIZE_CURVE.md`;
- `results/followup/shuffled3d/SHUFFLED3D.md`;
- `results/followup/repeated_cv/REPEATED_CV.md`;
- `results/followup/grasp_grid/GRASP_GRID.md`;
- `results/followup/duplicate_weighting/DUPLICATE_WEIGHTING.md`;
- `results/followup/ensemble_controls/ENSEMBLE_CONTROLS.md`.

Machine-readable outputs:

- `results/large_protocol/analysis.json`;
- `results/large_protocol/acceptance.json`;
- `results/large_protocol/large_p80_cv5_audit.json`;
- `results/large_protocol/large_p80_cv5_leakage.json`;
- `results/large_protocol/smartpocket_audit.json`;
- `results/large_protocol/smartpocket_graphs_audit.json`;
- `results/large_protocol/cv/<method>/selected.json`;
- `results/large_protocol/final/<method>/seed<seed>.json`;
- `results/large_protocol/external/<method>_seed<seed>.json`;
- `results/followup/ensemble_controls/ensemble_controls.json`.

Checkpoints are under `checkpoints/large/` and `checkpoints/duet/`.

## Caveats

- Fold sizes are equal, but positive-residue counts are not; homology
  constraints prevent splitting the largest components.
- RB9 is unavailable for GRASSP and the ERNIE-RNA R-GCN crossed control, so
  their internal comparison uses TE18/TL12/JL10.
- External secondary-structure inputs use a documented four-channel encoding
  of the released dot-bracket rather than the unavailable GRASSP preprocessing
  implementation.
- Four external CIFs have one unmodelled standard residue; coordinates were
  imputed from the nearest aligned residue and recorded in the audit.
- The external Jiang split has only two chains after canonical-test de-leaking.
- `hariboss_test` shares the training source and is not independent external
  evidence.
- The previous strict-split results are retained in
  `results/training/SUMMARY_LEGACY.md`.
- Repeated CV uses five final seeds rather than ten because each partition
  requires 30 final fits across the eight reported methods.
- The GRASSP grid screens every configuration on fold 0 but confirms only the
  top three on the remaining folds; this is a fixed-budget selection design,
  not a complete 24-point five-fold sweep.
- The tuned GRASSP final MCC (`0.215` ERNIE-RNA, `0.208` RNA-FM) is lower than
  the default RNA-FM run on the same shared splits, so the GRASSP advantage is
  not robust to the author-grid search.
- The family-wise 1000-resample bootstrap p for DUET ensemble versus CoBRA-M3
  MCC is `0.05195`; the seed-level conclusion is significant, but the
  chain-level robustness criterion is borderline.

## Reproduce

```powershell
.\run_large_protocol.ps1
```

The pipeline is resumable: completed fold, final-seed and external result
files are skipped. The final acceptance step fails on missing seeds,
threshold/epoch mismatch, chain-set mismatch or cross-fold homology leakage.
