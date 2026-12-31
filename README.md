<div align="center">

# PA-TCNet

### Pathology-Aware Temporal Calibration With Physiology-Guided Target Refinement for Cross-Subject Motor Imagery EEG Decoding in Stroke Patients

**IEEE Journal of Biomedical and Health Informatics · 2026**

[![IEEE JBHI paper](https://img.shields.io/badge/IEEE_JBHI-Paper-00629B.svg)](https://doi.org/10.1109/JBHI.2026.3768802)
[![Supplementary material](https://img.shields.io/badge/Supplementary-PDF-238636.svg)](./Supplementary_Material.pdf)
[![arXiv preprint](https://img.shields.io/badge/arXiv-2604.16554-b31b1b.svg)](https://arxiv.org/abs/2604.16554)

[Results](#results) · [Datasets](#datasets) · [Quick start](#quick-start) · [Training](#training) · [Citation](#citation) · [License](#license) · [Acknowledgments](#acknowledgments)

</div>

## Overview

**PA-TCNet** decodes whether a patient with stroke is imagining a left- or right-hand movement. It learns from labeled EEG trials across patients, then adapts to a new patient using that patient's unlabeled trials.

After a stroke, sensorimotor rhythms can be delayed or disrupted. A decoder can therefore make a confident prediction even when the EEG pattern provides little support for it. PA-TCNet combines two mechanisms to address this problem.

- **Pathology-aware Rhythmic State Mamba (PRSM)** tracks slow changes in sensorimotor rhythms and brief fluctuations within each trial.
- **Physiology-Guided Target Calibration (PGTC)** updates a pseudo-label only when the prediction is confident and the trial's motor-region activity matches the predicted class template.

![PA-TCNet learns from labeled source patients, screens target pseudo-labels through two gates, and uses the frozen decoder for final predictions.](./Fig/framework-jbhi.png)

## Results

### Table V · XW-Stroke

| Method | *p* | Accuracy (%) | Recall (%) | Precision (%) | F1 (%) | κ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| EEGNet | 0.06 | 62.52 ± 2.18 | 59.79 ± 2.66 | 62.99 ± 0.87 | 59.88 ± 1.53 | 0.237 ± 0.020 |
| ShallowConvNet | 0.02<sup>∗</sup> | 62.75 ± 0.60 | 57.21 ± 2.89 | 64.45 ± 1.06 | 59.86 ± 1.13 | 0.248 ± 0.010 |
| IFNet | 0.03<sup>∗</sup> | 63.15 ± 1.08 | 60.50 ± 1.88 | 65.74 ± 1.71 | 60.25 ± 1.19 | 0.261 ± 0.017 |
| EEGConformer | &lt;0.01<sup>∗∗</sup> | 61.79 ± 0.30 | 61.04 ± 2.20 | 65.49 ± 0.99 | 59.55 ± 0.91 | 0.241 ± 0.007 |
| MSCFormer | &lt;0.01<sup>∗∗</sup> | 60.15 ± 1.16 | 61.17 ± 6.49 | 63.59 ± 2.49 | 55.57 ± 3.31 | 0.185 ± 0.022 |
| DBConformer | &lt;0.01<sup>∗∗</sup> | 60.27 ± 0.75 | 63.75 ± 6.02 | 62.82 ± 1.52 | 57.70 ± 3.84 | 0.202 ± 0.015 |
| SlimSeiz | &lt;0.01<sup>∗∗</sup> | 58.75 ± 0.68 | 61.17 ± 6.82 | 58.83 ± 2.41 | 56.19 ± 3.93 | 0.161 ± 0.018 |
| UA-DANN | 0.02<sup>∗</sup> | 61.65 ± 1.46 | 60.17 ± 6.09 | 65.36 ± 2.83 | 58.79 ± 2.19 | 0.233 ± 0.029 |
| SSTDA | &lt;0.01<sup>∗∗</sup> | 61.65 ± 0.62 | **65.92** ± 2.28 | 62.92 ± 1.46 | 61.53 ± 1.42 | 0.233 ± 0.012 |
| SSAS | &lt;0.01<sup>∗∗</sup> | 58.50 ± 0.63 | 59.04 ± 0.85 | 58.46 ± 0.70 | 58.61 ± 0.56 | 0.170 ± 0.013 |
| MSD-DDA | &lt;0.01<sup>∗∗</sup> | 61.29 ± 0.58 | 63.38 ± 4.60 | 65.25 ± 2.65 | 59.55 ± 2.09 | 0.223 ± 0.011 |
| RMETNet | &lt;0.01<sup>∗∗</sup> | 60.50 ± 0.90 | 61.96 ± 1.85 | 60.50 ± 1.26 | 60.69 ± 1.10 | 0.209 ± 0.022 |
| **PA-TCNet** | — | **64.92** ± 1.17 | 61.17 ± 1.02 | **68.37** ± 1.50 | **61.65** ± 1.05 | **0.298** ± 0.023 |

### Table VI · 2019-Stroke

| Method | *p* | Accuracy (%) | Recall (%) | Precision (%) | F1 (%) | κ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| EEGNet | 0.01<sup>∗</sup> | 61.83 ± 1.39 | 54.27 ± 3.28 | 65.99 ± 2.54 | 55.99 ± 2.01 | 0.237 ± 0.028 |
| ShallowConvNet | &lt;0.01<sup>∗∗</sup> | 60.18 ± 0.56 | 58.47 ± 1.70 | 63.39 ± 1.72 | 57.19 ± 1.25 | 0.204 ± 0.011 |
| IFNet | &lt;0.01<sup>∗∗</sup> | 61.25 ± 1.02 | 54.57 ± 2.16 | 67.19 ± 2.67 | 53.50 ± 1.88 | 0.225 ± 0.020 |
| EEGConformer | &lt;0.01<sup>∗∗</sup> | 64.83 ± 1.15 | 59.57 ± 2.88 | 69.96 ± 3.49 | 56.81 ± 2.54 | 0.297 ± 0.023 |
| MSCFormer | &lt;0.01<sup>∗∗</sup> | 63.08 ± 1.83 | **68.93** ± 8.79 | 63.58 ± 2.72 | 60.15 ± 4.23 | 0.262 ± 0.037 |
| DBConformer | &lt;0.01<sup>∗∗</sup> | 61.52 ± 1.11 | 61.30 ± 8.04 | 62.02 ± 5.46 | 54.78 ± 4.52 | 0.230 ± 0.022 |
| SlimSeiz | &lt;0.01<sup>∗∗</sup> | 58.97 ± 0.48 | 55.70 ± 4.26 | 65.05 ± 6.16 | 51.92 ± 3.02 | 0.179 ± 0.010 |
| UA-DANN | 0.02<sup>∗</sup> | 57.77 ± 0.82 | 57.57 ± 8.86 | 62.66 ± 2.53 | 53.63 ± 4.95 | 0.155 ± 0.016 |
| SSTDA | 0.14 | 65.53 ± 2.31 | 57.27 ± 4.95 | 68.68 ± 4.30 | 56.75 ± 4.59 | 0.311 ± 0.046 |
| SSAS | &lt;0.01<sup>∗∗</sup> | 52.75 ± 0.52 | 52.00 ± 1.12 | 52.77 ± 0.50 | 52.27 ± 0.77 | 0.055 ± 0.010 |
| MSD-DDA | 0.03<sup>∗</sup> | 60.23 ± 0.88 | 59.47 ± 4.43 | 62.72 ± 0.80 | 58.01 ± 2.60 | 0.205 ± 0.018 |
| RMETNet | &lt;0.01<sup>∗∗</sup> | 59.38 ± 1.13 | 62.10 ± 6.95 | 59.56 ± 2.45 | 58.71 ± 3.84 | 0.188 ± 0.023 |
| **PA-TCNet** | — | **71.90** ± 2.07 | 67.80 ± 3.41 | **73.26** ± 2.31 | **66.90** ± 2.75 | **0.438** ± 0.041 |

### Table VII · Ablation accuracy

| Variant | XW-Stroke (%) | 2019-Stroke (%) |
| :--- | ---: | ---: |
| **PA-TCNet** | **64.92** ± 1.17 | **71.90** ± 2.07 |
| Without PGTC | 63.13 ± 0.86<sup>∗</sup> | 63.12 ± 1.33<sup>∗∗</sup> |
| Without PRSM | 63.42 ± 0.98<sup>∗</sup> | 67.17 ± 2.57<sup>∗</sup> |
| Without dynamic pseudo-label updates | 63.46 ± 0.76<sup>∗</sup> | 67.50 ± 1.87<sup>∗</sup> |
| Without ROI consistency screening | 62.85 ± 0.83<sup>∗∗</sup> | 70.37 ± 2.39 |
| Without context injection | 63.63 ± 1.01<sup>∗</sup> | 69.08 ± 0.86<sup>∗∗</sup> |

Tables V–VII report mean ± standard deviation across five random seeds. In Tables V and VI, *p* values come from two-sided Wilcoxon signed-rank tests of patient-level accuracy against PA-TCNet. After Benjamini–Hochberg correction, <sup>∗</sup> denotes *p* &lt; 0.05 and <sup>∗∗</sup> denotes *p* &lt; 0.01. See [Supplementary Table S3](./Supplementary_Material.pdf).

### Table VIII · Computational complexity and inference efficiency

| Dataset | Parameters | FLOPs | Model size | Latency | Peak GPU memory |
| :--- | ---: | ---: | ---: | ---: | ---: |
| XW-Stroke | 53.53 K | 46.43 M | 0.204 MB | 9.12 ms | 16.72 MB |
| 2019-Stroke | 80.65 K | 161.83 M | 0.308 MB | 11.85 ms | 38.72 MB |

## Datasets

Both datasets contain left- and right-hand motor imagery trials. The links below lead to the original recordings on Figshare. Input dimensions refer to a single trial after preprocessing.

| Dataset | Patients analyzed | Trials per patient | Recording rate | Channels × samples |
| :--- | ---: | ---: | ---: | ---: |
| [XW-Stroke](https://doi.org/10.6084/m9.figshare.21679035.v5) | 24 of 50 | 40 | 500 Hz | 30 × 1,000 |
| [2019-Stroke](https://doi.org/10.6084/m9.figshare.7636301) | 15 of 15 | 80 | 512 Hz | 63 × 1,708 |

**2019-Stroke channel information**  
Because 2019-Stroke contains clinical data, please contact [T. Jia, the original dataset author](https://doi.org/10.6084/m9.figshare.7636301), directly to obtain the EEG channel information.

**Cohort selection.** The main XW-Stroke analysis used 24 patients who met predefined clinical criteria. [Tables S1–S2 and S4](./Supplementary_Material.pdf) document screening, describe the included and excluded patients, and compare the selected cohort with all 50 patients.

**Evaluation protocol.** The paper uses transductive leave-one-subject-out (LOSO) evaluation. Each fold holds out one patient. The remaining patients provide labeled training data. The model adapts to the held-out patient's unlabeled trials and then predicts on those same trials with its weights frozen.

## Model architecture

A multiscale convolutional encoder converts EEG signals into a sequence of temporal tokens. PRSM separates each sequence into a slow rhythmic component and a fast detail component. Their combined context controls how much information the state-space model retains and updates at each step.

![PRSM architecture showing the multiscale encoder, slow and fast branches, selective state updates, and classification head.](./Fig/prsm-jbhi.png)

<details>
<summary>Visualizing trial representations with t-SNE</summary>

The top row shows XW-Stroke and the bottom row shows 2019-Stroke. From left to right, the panels show the original EEG trials, the trials selected by PGTC, and the final PRSM representations. Solid points mark the held-out patient.

![Six t-SNE plots comparing source and target trials at three stages for both datasets.](./Fig/tsne-jbhi.png)

</details>

## Quick start

The following example checks the model's input and output shapes using synthetic data and randomly initialized weights. It requires only PyTorch and einops.

```bash
git clone https://github.com/wxk1224/PA-TCNet.git
cd PA-TCNet
python -m pip install torch "einops>=0.6"
```

From the repository root, run the following in Python.

```python
import torch
from Model.model import PATCNet

# Two XW-Stroke trials, each with 30 channels and 1,000 samples.
x = torch.randn(2, 30, 1000)
model = PATCNet(
    num_channels=30, num_classes=2, embedding_dim=30, depth=2,
    flattened_feature_dim=(1000 // 8 // 8) * 30,
).eval()

with torch.inference_mode():
    logits = model(x)
print(logits.shape)  # torch.Size([2, 2])
```

Each row contains two class logits. For intermediate features, call `model(x, return_features=True, return_block_details=True)`.

## Code structure

| File | Purpose |
| :--- | :--- |
| [`Model/model.py`](./Model/model.py) | EEG encoder, PRSM blocks, and classification head |
| [`Model/physiology.py`](./Model/physiology.py) | Motor regions of interest (ROIs), trial features, and class templates |
| [`Model/pgtc.py`](./Model/pgtc.py) | Confidence and ROI similarity checks for pseudo-label updates |
| [`Model/train.py`](./Model/train.py) | LOSO folds, supervised warm-up, target refinement, and evaluation |
| [`Supplementary_Material.pdf`](./Supplementary_Material.pdf) | Cohort selection, paired statistics, and individual patient results |

## Training

The original training environment used Python 3.12.12, PyTorch 2.5.1, and CUDA 12.4. The paper reports five runs with seeds 0–4, Adam, a learning rate of 0.001, weight decay of 0.001, and up to 200 epochs per fold.

### Dataset-specific settings

Table IV of the paper gives the settings for each dataset. The last column shows the defaults in `build_args()` before dataset configuration.

| Argument | XW-Stroke | 2019-Stroke | Parser default |
| :--- | ---: | ---: | ---: |
| `--batch-size` | 24 | 64 | 64 |
| `--alpha` | 0.98 | 0.95 | 0.95 |
| `--pgtc-confidence-threshold` | 0.60 | 0.60 | 0.90 |
| `--roi-threshold-floor` | 0.50 | 0.45 | 0.70 |
| `--pgtc-warmup-epochs` | 25 | 10 | 10 |

After warm-up, `alpha` weights the source loss and `1 - alpha` weights the target loss.

<details>
<summary>Additional training and model arguments</summary>

| Argument | Default | Purpose |
| :--- | :--- | :--- |
| `--dataset` | `XW_30Chs` | Dataset configuration and loader |
| `--channel-info-path` | Required | JSON file defining the motor ROIs |
| `--exp-name` | `pgtc_adaptation` | Experiment identifier |
| `--epochs` / `--patience` | 200 / 30 | Maximum epochs per fold and early stopping patience |
| `--lr` / `--weight-decay` | 0.001 / 0.001 | Adam learning rate and weight decay |
| `--seed` | 2 | Random seed for one run |
| `--gpu-id` / `--num-workers` | 0 / 0 | CUDA device index and data loader workers |
| `--eval-batch-size` | 64 | Reserved field. The current loaders use `--batch-size` throughout. |
| `--emb-size` / `--depth` | 30 / 2 | Token dimension and number of PRSM blocks |
| `--temporal-filters-per-branch` | 10 | Temporal filters in each encoder branch |
| `--spatial-multiplier` | 3 | Spatial filter expansion factor |
| `--pooling-size1` / `--pooling-size2` | 8 / 8 | Temporal pooling widths |
| `--dropout` | 0.5 | Dropout probability |
| `--subset-subjects` | 0 | A positive value limits the run to the first N patients |
| `--override-sub-list` | None | Explicit list of patient IDs |
| `--fast-dev-run` | False | Limit the run to two patients, eight epochs, and two warm-up epochs |

</details>

## Citation

```bibtex
@article{wang2026patcnet,
  author  = {Xiangkai Wang and Yun Zhao and Dongyi He and Qingling Xia and
             Gen Li and Nizhuan Wang and Ningxiao Peng and Bin Jiang},
  title   = {{PA-TCNet}: Pathology-Aware Temporal Calibration With
             Physiology-Guided Target Refinement for Cross-Subject
             Motor Imagery {EEG} Decoding in Stroke Patients},
  journal = {IEEE Journal of Biomedical and Health Informatics},
  year    = {2026},
  doi     = {10.1109/JBHI.2026.3768802}
}
```

## License

The code in this repository is licensed under the [PolyForm Noncommercial License 1.0.0](./LICENSE). For permission to reuse or redistribute the code beyond the terms of this license, please contact [Xiangkai Wang](mailto:kevinwang@stu.cqut.edu.cn), the first author of the [paper](https://doi.org/10.1109/JBHI.2026.3768802).

## Acknowledgments

We thank Liu et al. for sharing [XW-Stroke](https://doi.org/10.6084/m9.figshare.21679035.v5) and T. Jia for sharing [2019-Stroke](https://doi.org/10.6084/m9.figshare.7636301). These public EEG datasets made it possible to evaluate PA-TCNet across two cohorts of patients with stroke.

We also thank the authors of [EEGNet](https://github.com/vlawhern/arl-eegmodels), [IFNet](https://github.com/Jiaheng-Wang/IFNet), [EEG Conformer](https://github.com/eeyhsong/EEG-Conformer), [DBConformer](https://github.com/wzwvv/DBConformer), and [SlimSeiz](https://github.com/guoruilu/SlimSeiz) for making their implementations publicly available.
