# GRASSP RNA-FM dedup run audit

Audit date: 2026-12-10

## Scope

This audit checks the GRASSP RNA-FM exact-duplicate removal arm used in
`results/followup/duplicate_weighting/analysis.json` and Fig. 4b.

The seed order is `[42, 0, 1, 2, 3, 7, 11, 13, 17, 23]`. Seeds `0`, `7`, `11` and `17` have a raw
dedup MCC of exactly `0.0`. This is a source-result value, not a plotting or aggregation artefact.
The values shown in Fig. 4b are dedup-minus-group differences and are not these raw zeros.

## Cause

All four runs used the fixed OOF threshold `0.48999999999999994`. Every test probability exceeded
that threshold in all four runs. Consequently, `TN` was zero and MCC was zero by construction.
Seed `23` showed a near-equivalent failure, with a positive prediction fraction of `0.9927`.

The failures are not caused by a constant probability output. For example, seed `0` had test
probabilities from `0.5184` to `0.6722`. Its per-benchmark AUC values were `0.6373`, `0.7291` and
`0.6515`, and its AUPRC values were `0.4407`, `0.6222` and `0.4985`.

## Threshold selection

The pooled seed-42 OOF predictions spanned five folds and contained 14,052 validation residues.
At the selected threshold `0.49`, the OOF positive fraction was `0.4155` and MCC was `0.2400`.
Threshold selection was therefore not all-positive on the OOF data. The all-positive behaviour
appeared only after final refitting on the deduplicated pool.

## Checkpoint checks

All ten dedup GRASSP checkpoints have distinct SHA-256 hashes. Each checkpoint records seed, fold,
threshold and selected epoch consistent with its result JSON:

- `fold = None`
- `threshold = 0.48999999999999994`
- `selected_epoch = 79`

The checkpoint metadata string `record weight = 1 / homology-cluster size` is not a reliable
record of the sampling mode. The training function writes this string whenever a non-null weight
dictionary is supplied, including the uniform dictionary in which every record has weight `1.0`.
The current ablation script explicitly supplies uniform weights for both the uniform and dedup
arms. This metadata field should be corrected upstream, but it does not explain the four zeros.

## Interpretation

The four zeros are genuine model outputs at the fixed threshold. They reflect a threshold-transfer
failure after final refitting on the smaller deduplicated pool, not a missing prediction or a
figure bug. The MCC contrast therefore mixes probability ranking with threshold calibration and
should not be described as a pure estimate of duplicate information.

The manuscript retains all four values, states that they are raw dedup MCC values rather than
plotted differences, and reports AUC and AUPRC alongside the thresholded MCC contrast.

## Recommended upstream follow-up

1. Reconfirm the four affected checkpoints on an independently reconstructed final-training job.
2. Record the actual sampling mode in checkpoint metadata rather than a fixed descriptive string.
3. Evaluate a final-refit calibration procedure that does not reuse the OOF threshold unchanged,
   such as nested OOF calibration or a final-like validation partition.
4. Do not reselect thresholds on the test benchmarks for the primary result.
