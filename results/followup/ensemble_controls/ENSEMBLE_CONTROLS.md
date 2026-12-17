# Ensemble ablation and same-architecture input controls

No model was retrained. Member probabilities were averaged equally, and
the decision threshold for each composed predictor was selected from
pooled out-of-fold predictions using the same rule as the primary ensemble.

## DUET tower ablations on four internal benchmarks

| Predictor | Members | MCC | Delta vs DUET | 95% CI | Holm p |
|:--|:--|--:|--:|:--|--:|
| DUET ensemble | graph + TCN + dense | 0.240 | reference | -- | -- |
| graph + TCN | duet_graph, duet_tcn | 0.224 | -0.016 | -0.027 to -0.005 | 0.01969 |
| graph + dense | duet_graph, duet_dense | 0.216 | -0.024 | -0.040 to -0.007 | 0.01969 |
| TCN + dense | duet_tcn, duet_dense | 0.228 | -0.011 | -0.016 to -0.006 | 0.002341 |

## Same-architecture heterogeneous-input ensembles on three shared benchmarks

| Predictor | MCC | Matched single | Delta vs single | Holm p | Delta vs DUET | Holm p |
|:--|--:|--:|--:|--:|--:|--:|
| R-GCN three-input ensemble | 0.219 | 0.212 | +0.007 | 0.2228 | -0.008 | 0.2057 |
| GRASSP two-encoder ensemble | 0.296 | 0.261 | +0.035 | 2.486e-05 | +0.068 | 1.074e-06 |

The DUET ensemble mean on the same three benchmarks is 0.227.

## GRASSP two-encoder ensemble versus DUET, seven internal metrics

| Metric | DUET | GRASSP ensemble | Delta (GRASSP - DUET) | Holm p |
|:--|--:|--:|--:|--:|
| MCC | 0.227 | 0.296 | +0.068 | 3.759e-06 |
| AUC | 0.672 | 0.697 | +0.024 | 0.0001178 |
| AUPRC | 0.494 | 0.538 | +0.044 | 2.282e-05 |
| F1 | 0.473 | 0.529 | +0.056 | 0.002042 |
| Precision | 0.503 | 0.541 | +0.038 | 0.001174 |
| Recall | 0.458 | 0.520 | +0.062 | 0.03089 |
| GMean | 0.587 | 0.633 | +0.046 | 0.002042 |

## Operational comparison, GRASSP RNA-FM versus DUET

Parameter ratio (DUET / GRASSP): 17.4x.
Latency ratio (DUET / GRASSP): 5.0x.

| Set | Metric | DUET | GRASSP RNA-FM | Delta (DUET - GRASSP) | Holm p |
|:--|:--|--:|--:|--:|--:|
| Internal, 3 shared | MCC | 0.227 | 0.261 | -0.033 | 6.699e-05 |
| Internal, 3 shared | AUC | 0.672 | 0.686 | -0.014 | 0.01047 |
| Internal, 3 shared | AUPRC | 0.494 | 0.509 | -0.015 | 0.06891 |
| External, 2 sets | MCC | 0.246 | 0.243 | +0.003 | 0.9523 |
| External, 2 sets | AUC | 0.730 | 0.740 | -0.010 | 0.256 |
| External, 2 sets | AUPRC | 0.273 | 0.312 | -0.039 | 0.02908 |