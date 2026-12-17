# Downstream inference cost

Device: CPU with 1 thread.
Shared benchmark chains: 39.
Repeats: 5 after one warmup.

The measurement starts from precomputed frozen-language-model features and graph tensors. It excludes language-model embedding extraction, RNAfold and GRASSP graph construction.

| Model | Parameters | Mean ms | ms / chain | Chains / s |
|:--|--:|--:|--:|--:|
| DUET graph | 386,433 | 59.95 | 1.54 | 650.55 |
| DUET TCN | 524,897 | 91.43 | 2.34 | 426.54 |
| DUET DenseNet | 652,577 | 99.85 | 2.56 | 390.59 |
| DUET ensemble | 1,563,907 | 248.24 | 6.37 | 157.11 |
| GRASSP RNA-FM | 89,957 | 49.89 | 1.28 | 781.71 |
