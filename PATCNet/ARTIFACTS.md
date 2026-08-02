# PATCNet Release Artifacts

This repository keeps only the curated best checkpoints and reference result
files needed for retesting PATCNet.

## Best Checkpoints

- `PATCNet/checkpoints/XW_30Chs/`: 24 best LOSO fold checkpoints for the
  XW_30Chs cohort.
- `PATCNet/checkpoints/TY_250hz_new_full/`: 15 best LOSO fold checkpoints for
  the TY_250hz_new_full cohort.

Checkpoint files use Git LFS via `.gitattributes`.

## Result Files

- `PATCNet/reference_results/XW_30Chs/summary.csv`
- `PATCNet/reference_results/XW_30Chs/subject_metrics.csv`
- `PATCNet/reference_results/TY_250hz_new_full/summary.csv`
- `PATCNet/reference_results/TY_250hz_new_full/subject_metrics.csv`

Recorded reference accuracy:

| Dataset | Mean Acc | Std |
| --- | ---: | ---: |
| XW_30Chs | 0.6822916667 | 0.0512749770 |
| TY_250hz_new_full | 0.7333333333 | 0.1871199853 |

Large generated experiment directories, local preprocessed datasets, logs, and
visualization outputs are intentionally excluded from the upload package.
