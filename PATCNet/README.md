# PATCNet

Standalone code package for the PA-TCNet / CMamba backbone used in the XW-Stroke and TY/2019-Stroke experiments.

## Contents

```text
PATCNet/
  patcnet/                       # model package
  configs/                       # best-run configs copied from final_report_after_run artifacts
  data/preprocessed/             # PATCNet-local preprocessed datasets
  checkpoints/                   # best checkpoints for XW_30Chs and TY_250hz_new_full
  reference_results/             # saved subject metrics and summary CSVs
  scripts/retest_checkpoints.py  # strict checkpoint retest script
  scripts/preprocess_xw_ty_0p5_38hz.py
  requirements.txt
```

## Model

Both copied experiments use the same PATCNet / CMamba backbone:

```text
Multi-scale patch embedding
  -> learnable positional encoding
  -> rhythmic-state-aware Mamba encoder blocks
  -> final LayerNorm
  -> classifier
```

The historical checkpoint namespaces differ:

- XW checkpoints use the CFSPMNet namespace: `patch_embedding`, `position_encoding`, `temporal_encoder`, `prediction_head`, `rhythmic_calibration`.
- TY checkpoints use the CMamba namespace: `cnn`, `position`, `mamba_encoder`, `classifier`, `freq_fusion`.

`patcnet.checkpoint.load_patcnet_checkpoint()` normalizes these keys automatically.

## Minimal usage

```python
import json
from pathlib import Path

import torch

from patcnet import build_patcnet_from_config, load_patcnet_checkpoint

root = Path("PATCNet")
config = json.loads((root / "configs" / "TY_250hz_new_full_best_config.json").read_text())
model = build_patcnet_from_config(config)
load_patcnet_checkpoint(
    model,
    root / "checkpoints" / "TY_250hz_new_full" / "sub1_fold1_epoch13_acc0.7750_loss0.6281.pth",
    strict=True,
)
model.eval()
```

## Reproduce checkpoint metrics

Use the same environment used by the previous audit:

```powershell
D:\Software\Anaconda\envs\wxk_eeg_dl_win\python.exe PATCNet\scripts\retest_checkpoints.py --root PATCNet --dataset all --device cuda
```

Expected strict retest status on 2026-07-31:

- XW_30Chs: strict load OK, subject metrics match the saved CSV exactly.
- TY_250hz_new_full: strict load OK, current forward recomputation gives `0.7325 ± 0.1880` accuracy, while the saved report CSV records `0.7333 ± 0.1871`.

TY differs by one boundary trial in subject 11 under the current torch/CUDA environment; the saved checkpoint loss still matches the training log to four decimals.

## Data paths

Historical retest data are read from:

- `D:/Users/wxk/Datasets/preprocessed/XW-Stroke`
- `D:/Users/wxk/Datasets/preprocessed/TY-Stroke`

Override if needed:

```powershell
D:\Software\Anaconda\envs\wxk_eeg_dl_win\python.exe PATCNet\scripts\retest_checkpoints.py --xw-root D:\path\to\XW-Stroke --ty-root D:\path\to\TY-Stroke
```

## PATCNet-local 0.5-38 Hz preprocessing

The new preprocessing variant keeps the original XW/TY preprocessing logic and only changes the filtering band from `8-30 Hz` to `0.5-38 Hz`.

Generate both datasets:

```powershell
D:\Software\Anaconda\envs\wxk_eeg_dl_win\python.exe PATCNet\scripts\preprocess_xw_ty_0p5_38hz.py --dataset all --overwrite
```

Outputs:

- `PATCNet/data/preprocessed/XW_30Chs_0p5_38hz`
- `PATCNet/data/preprocessed/TY_250hz_new_full_0p5_38hz`
- `PATCNet/data/preprocessed/validation_0p5_38hz.json`

Dataset names supported by `patcnet.data.load_subject()`:

- `XW_30Chs_0p5_38hz`
- `TY_250hz_new_full_0p5_38hz`

Config files:

- `PATCNet/configs/XW_30Chs_0p5_38hz_config.json`
- `PATCNet/configs/TY_250hz_new_full_0p5_38hz_config.json`
