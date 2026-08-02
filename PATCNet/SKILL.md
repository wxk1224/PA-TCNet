# 对比模型代码位置

约定：后续本文件 `PATCNet/SKILL.md` 简称为“md文件”。

所有路径均相对于 `PATCNet` 目录。

| 类别 | 论文对比模型 | 模型代码位置 | 训练/入口位置 |
|---|---|---|---|
| CNN-based | EEGNet | `baseline/EEGNet.py` | 由 baseline 统一训练脚本调用 |
| CNN-based | ShallowConvNet | `baseline/ShallowConvNet.py` | 由 baseline 统一训练脚本调用 |
| CNN-based | IFNet | `baseline/IFNet.py` | 由 baseline 统一训练脚本调用 |
| Transformer-based | EEGConformer | `baseline/Conformer.py` | 由 baseline 统一训练脚本调用；代码类名为 `Conformer` |
| Transformer-based | MSCFormer | `baseline/MSCFormer.py` | 由 baseline 统一训练脚本调用 |
| Transformer-based | DBConformer | `baseline/DBConformer.py` | 由 baseline 统一训练脚本调用 |
| Mamba-based | SlimSeiz | `baseline/SlimSeiz.py` | 由 baseline 统一训练脚本调用 |
| Transfer / DA | UA-DANN | `baseline/UA_DANN/net.py` | `baseline/UA_DANN/train_UADANN.py` |
| Transfer / DA | SSTDA | `baseline/SSTDA/net.py` | `baseline/SSTDA/train_SSTDA.py` |
| Transfer / DA | SSAS | `baseline/SSAS/SSAS-raw-main/new_network.py`; `baseline/SSAS/SSAS-raw-main/network.py` | `baseline/SSAS/run_stroke_ssas.py` |

补充说明：

- UA-DANN 在代码中主要类名为 `UADAAN`，入口脚本名为 `train_UADANN.py`。
- SSTDA 的核心模型类名为 `PTSFN`。
- SSAS 的原始核心网络实现主要在 `SSAS-raw-main/new_network.py` 和 `SSAS-raw-main/network.py`；PATCNet XW/TY 原始 EEG 实验入口为 `baseline/SSAS/run_stroke_ssas.py`。
- PA-TCNet 是本文方法，不计入上述对比模型列表。

## 论文对比模型结果对应 Seed

说明：论文正文未单独列出对比模型 seed；下表根据论文表格结果索引文件 `../experiments/My_v4/Paper/overall_performance_table_records.csv` 中的 `source_path`，逐项反查对应历史实验目录 `logs/log.txt` 的 `seed` 字段得到。

| 数据集 | 对比模型 | 论文表格 Acc | 使用的 seed | 历史结果来源 |
|---|---:|---:|---:|---|
| XW-Stroke | EEGNet | 61.56 | 1 | `../experiments/My/Task/baseline/XW_30Chs/EEGNet/20260318_180328_single_eegnet_xw` |
| XW-Stroke | ShallowConvNet | 62.29 | 1 | `../experiments/My/Task/baseline/XW_30Chs/Deep4Net/20260304_214215_baseline_LOSO` |
| XW-Stroke | IFNet | 61.88 | 1 | `../experiments/My/Task/baseline/XW_30Chs/IFNet/20260304_220406_baseline_LOSO` |
| XW-Stroke | EEGConformer | 61.67 | 1 | `../experiments/My/Task/baseline/XW_30Chs/Conformer/20260318_185029_sigsearch_conformer_xw_s1_lr0p001` |
| XW-Stroke | MSCFormer | 58.96 | 1 | `../experiments/My/Task/baseline/XW_30Chs/MSCFormer/20260304_220628_baseline_LOSO` |
| XW-Stroke | DBConformer | 61.15 | 1 | `../experiments/My/Task/baseline/XW_30Chs/DBConformer/20260304_223033_baseline_LOSO` |
| XW-Stroke | SlimSeiz | 58.75 | 1 | `../experiments/My/Task/baseline/XW_30Chs/SlimSeiz/20260304_222251_baseline_LOSO` |
| XW-Stroke | UA-DANN | 58.33 | 1 | `../experiments/My/Task/UA_DANN/XW_30Chs/UA-DAAN/20260305_182425_UADAAN_LOSO` |
| XW-Stroke | SSTDA | 62.60 | 1 | `../experiments/My/Task/SSTDA/XW_30Chs/SSTDA/20260305_210753_SSTDA_LOSO` |
| XW-Stroke | SSAS | 60.42 | 1 | `../experiments/My/Task/SSAS/XW_30Chs/20260319_150440_oa_ssas` |
| 2019-Stroke | EEGNet | 55.83 | 1 | `../experiments/v3_baseline/TY_250hz_full/EEGNet/20260315_153525_baseline_last` |
| 2019-Stroke | ShallowConvNet | 57.25 | 1 | `../experiments/v3_baseline/TY_250hz_full/Deep4Net/20260315_154816_baseline_last` |
| 2019-Stroke | IFNet | 55.42 | 1 | `../experiments/v3_baseline/TY_250hz_full/IFNet/20260315_162112_baseline_last` |
| 2019-Stroke | EEGConformer | 58.17 | 1 | `../experiments/v3_baseline/TY_250hz_full/Conformer/20260315_160745_baseline_last` |
| 2019-Stroke | MSCFormer | 60.08 | 1 | `../experiments/v3_baseline/TY_250hz_full/MSCFormer/20260315_162644_baseline_last` |
| 2019-Stroke | DBConformer | 56.17 | 1 | `../experiments/v3_baseline/TY_250hz_full/DBConformer/20260315_171517_baseline_last` |
| 2019-Stroke | SlimSeiz | 57.33 | 42 | `../experiments/My/Task/baseline/TY_250hz_full/SlimSeiz/20260318_215817_sigsearch_slimseiz_tyfull_s42_lr0p001` |
| 2019-Stroke | UA-DANN | 61.75 | 1 | `../experiments/My/Task/UA_DANN/TY_250hz_full/UA-DAAN/20260315_192339_UADAAN_LOSO` |
| 2019-Stroke | SSTDA | 63.50 | 2 | `../experiments/My/Task/SSTDA/TY_250hz_full/SSTDA/20260315_193409_SSTDA_LOSO` |
| 2019-Stroke | SSAS | 65.08 | 1 | `../experiments/My/Task/SSAS/TY_250hz_full/20260319_150440_oa_ssas` |

结论：

- XW-Stroke 所有对比模型结果均使用 seed=1。
- 2019-Stroke 中除 SlimSeiz 和 SSTDA 外，其余对比模型结果均使用 seed=1。
- 2019-Stroke 的 SlimSeiz 使用 seed=42。
- 2019-Stroke 的 SSTDA 使用 seed=2。

## PA-TCNet / PATCNet 对应 Seed

注意区分两类结果：

| 结果来源 | 数据集 | Acc | seed | 证据位置 |
|---|---|---:|---:|---|
| 论文表格 PA-TCNet 行 | XW-Stroke | 66.56 | 2 | `../experiments/My_v4/Best_Results_Current/XW_30Chs/20260323_042332_sens_b_batch_size_24/logs/log.txt` 与 `results/config.json` |
| 论文表格 PA-TCNet 行 | 2019-Stroke | 72.75 | 2 | `../experiments/My_v4/Best_Results_Current/TY_250hz_new_full/20260320_144301_sens_a_pseudo_threshold_0p6_formalA/logs/log.txt` 与 `results/config.json` |
| 当前 `PATCNet` 目录保存的 best config | XW-Stroke | 对应后续严格复现 best artifact | 17 | `configs/XW_30Chs_best_config.json` |
| 当前 `PATCNet` 目录保存的 best config | 2019-Stroke | 对应后续严格复现 best artifact | 2 | `configs/TY_250hz_new_full_best_config.json` |

结论：

- 如果复现“论文表格中的 PA-TCNet 行”，XW 和 2019-Stroke 都用 seed=2。
- 如果复现当前 `PATCNet` 目录内保存的 best config，XW 用 seed=17，2019-Stroke 用 seed=2。

### 论文 PA-TCNet 结果对应的原始 config

这里的 seed 以论文表格结果目录中保存的 `results/config.json` 为准，不使用后续复现/迁移到 `PATCNet/configs` 下的配置推断。

| 论文结果 | 结果文件 | 对应 config | model / variant | seed | 关键配置 |
|---|---|---|---|---:|---|
| XW-Stroke PA-TCNet，Acc 66.56 | `../experiments/My_v4/Best_Results_Current/XW_30Chs/20260323_042332_sens_b_batch_size_24/results/CMamba_woFreqGuide_subject_metrics.csv` | `../experiments/My_v4/Best_Results_Current/XW_30Chs/20260323_042332_sens_b_batch_size_24/results/config.json` | `CMamba_woFreqGuide` | 2 | `lr=0.001`, `epochs=200`, `batch_size=24`, `eval_batch_size=40`, `dropout=0.5`, `patience=30`, `pseudo_threshold=0.6`, `alpha=0.98`, `use_freq_guide=False`, `use_entropy_weight=True` |
| 2019-Stroke PA-TCNet，Acc 72.75 | `../experiments/My_v4/Best_Results_Current/TY_250hz_new_full/20260320_144301_sens_a_pseudo_threshold_0p6_formalA/results/PGTC_woEntropy_subject_metrics.csv` | `../experiments/My_v4/Best_Results_Current/TY_250hz_new_full/20260320_144301_sens_a_pseudo_threshold_0p6_formalA/results/config.json` | `PGTC_woEntropy` | 2 | `lr=0.001`, `epochs=200`, `batch_size=64`, `eval_batch_size=64`, `dropout=0.5`, `patience=30`, `pseudo_threshold=0.6`, `alpha=0.95`, `use_freq_guide=True`, `use_entropy_weight=False` |

结论：论文表格中 PA-TCNet 的 XW 和 2019-Stroke 结果对应 config 均为 `seed=2`。

## 对比模型训练口径

### 论文声明的统一实验口径

- 数据预处理：原论文表格结果使用 8-30 Hz 带通滤波，随后降采样到 250 Hz，并做 CAR、基线校正、ICA 等预处理。
- 划分方式：LOSO（Leave-One-Subject-Out）。每一轮一个被试作为目标/测试被试，其余被试作为源域/训练被试。
- XW-Stroke：只使用筛选后的 24 名被试，即 `[2, 5, 8, 9, 11, 12, 14, 17, 21, 23, 24, 26, 27, 28, 30, 32, 33, 37, 38, 43, 44, 47, 49, 50]`。
- 2019-Stroke：使用全部 15 名被试。
- 指标汇总：每个 LOSO fold 得到一个目标被试结果，最终报告所有目标被试上的 mean ± std。代码中 std 为 `np.std`。
- 标签使用原则：目标被试不作为带标签源域训练数据参与训练。

### 本地论文表格结果的实际复现口径

这部分以 `../experiments/My_v4/Paper/overall_performance_table_records.csv` 中的 `source_path` 反查历史实验日志为准。

#### 普通 supervised baseline

适用模型：EEGNet、ShallowConvNet、IFNet、EEGConformer、MSCFormer、DBConformer、SlimSeiz。

- 训练数据：源域被试的带标签 trial。
- 测试数据：当前 LOSO 目标被试。
- 训练损失：CrossEntropyLoss，其中普通 baseline 脚本使用 `label_smoothing=0.1`。
- 优化器：Adam。
- 学习率：`lr=0.001`。
- 权重衰减：`weight_decay=0.001`。
- 最大 epoch：`epochs=200`。
- Early stopping：`patience=30`，根据目标被试验证 loss 停止。
- 模型选择：每个 fold 按目标被试验证 Acc 保存 best checkpoint，最后重载 best checkpoint 计算该 fold 指标。
- XW batch size：`40`。
- 2019-Stroke batch size：`64`。
- dropout：大多数为 `0.35`；XW 的 EEGNet 和 EEGConformer 历史结果使用 `0.5`。

#### UA-DANN

- 训练数据：源域带标签 trial + 目标域 trial。
- 目标域标签：训练损失中不使用目标域标签；目标域标签用于每个 epoch 的评估、early stopping 和 best checkpoint 选择。
- 输入特征：使用 DE 特征，即对每个 trial 沿时间维计算方差后取 differential entropy，输入形状变为通道级特征。
- 优化器：Adam。
- 学习率：`lr=0.001`。
- 权重衰减：`weight_decay=0.001`。
- 最大 epoch：`epochs=200`。
- Early stopping：`patience=30`。
- 模型选择：每个 fold 按目标被试 Acc 保存 best checkpoint。
- XW：`batch_size=40`，`dropout=0.2`，`seed=1`。
- 2019-Stroke：`batch_size=64`，`dropout=0.5`，`seed=1`。

#### SSTDA

- 训练数据：源域带标签 trial + 目标域无标签 trial。
- 目标域标签：训练伪标签更新不使用真实目标标签；目标域真实标签用于每个 epoch 的评估、early stopping 和 best checkpoint 选择。
- 对齐：训练前做 Euclidean Alignment。
- 训练损失：`alpha * source_loss + (1 - alpha) * target_pseudo_loss`。
- `alpha=0.95`，`beta=0.5`。
- 最大 epoch：`epochs=200`。
- Early stopping：`patience=30`。
- 模型选择：每个 fold 按目标被试 Acc 保存 best checkpoint。
- XW：`batch_size=40`，`dropout=0.5`，`weight_decay=0.1`，`seed=1`。
- 2019-Stroke：`batch_size=64`，`dropout=0.5`，`weight_decay=0.001`，`seed=2`。

#### SSAS

- 训练数据：源域/目标域按 SSAS 原始流程做 source selection 与 adaptation。
- 阶段设置：`epochs_1=100`，`epochs_2=200`。
- 学习率：`lr=0.001`。
- seed：`1`。
- XW：论文表格中的 SSAS 结果来自已有 OA-SSAS 结果复用，并筛选出 XW 24 名论文被试；对应表格 seed 记录为 `1`。
- 2019-Stroke：按 OA-SSAS stroke 脚本重新跑 LOSO，`batch_size=16`。

### 关键注意事项

- 如果目标是“复现论文表格数字”，应沿用上述历史实验口径，包括按目标被试评估结果保存 best checkpoint。
- 如果目标是更严格的无标签跨被试泛化评估，则需要重新定义模型选择规则，例如只用源域验证集或固定 epoch；这会导致结果不再直接等同于论文表格数字。
- 当前新预处理的 0.5-38 Hz 数据不是论文表格口径；在该数据上重跑对比模型时，应明确标注为新的滤波设置实验。

## 后续统一对比模型训练口径

以下为后续在 `PATCNet` 目录中重新训练/复现实验时采用的统一口径。该口径优先于上面的历史结果口径；历史口径仅用于解释论文表格已有结果来源。

### 统一训练超参数

| 项目 | 统一设置 |
|---|---:|
| 初始学习率 | `0.001` |
| 最大 epoch | `200` |
| XW batch size | `40` |
| TY batch size | `64` |
| dropout | `0.5` |
| early stopping patience | `30` |

## 2026-08-01 current experiment scope update

- XW new 0.5-38 Hz experiment now uses full 50-subject LOSO.
- Active XW config: `configs/XW_30Chs_0p5_38hz_config.json`.
- Active XW `sub_list`: `[1, 2, 3, ..., 50]`.
- This full-50 rule applies to new experiments under `PATCNet/experiments`.
- Historical paper-table XW results remain 24-subject results and should not be mixed with this new full-50 run.

### 统一 GPU 调度口径

| 项目 | 统一设置 |
|---|---:|
| GPU 数量 | 双卡 |
| 单卡占用阈值 | `75%` |
| 单卡最大任务数 | `5` |
| 双卡最大总任务数 | `10` |

### 执行说明

- 后续所有对比模型默认按上述统一超参数运行。
- XW 与 TY 只在 batch size 上区分：XW 使用 `40`，TY 使用 `64`。
- dropout 统一设置为 `0.5`，不再沿用历史结果中部分 baseline 的 `0.35`。
- 早停统一使用 patience `30`。
- GPU 调度时，当某张卡占用超过 `75%` 时，不再向该卡追加任务。
- 每张卡最多同时运行 `5` 个任务；两张卡合计最多 `10` 个任务。
- 若某个模型代码中没有 dropout 参数，应记录为“不适用/模型内部未暴露”，不要强行改结构，除非后续明确要求统一改模型结构。

## 2026-08-01 MSD-DDA / RMETNet PATCNet adapter status

Scope: the following entries are for the new `PATCNet` 0.5-38 Hz XW/TY experiments. They are not historical paper-table result paths.

### Shared stroke dataset adapter

- Location: `baseline/stroke_data.py`
- Reads:
  - XW: `data/preprocessed/XW_30Chs_0p5_38hz/sub-XX.npz`
  - TY: `data/preprocessed/TY_250hz_new_full_0p5_38hz/Sub-XX.npz`
- Config source:
  - `configs/XW_30Chs_0p5_38hz_config.json`
  - `configs/TY_250hz_new_full_0p5_38hz_config.json`
- Loader output rule:
  - raw EEG shape is normalized to `(trials, channels, samples)`.
  - TY longer subjects are trimmed/padded to config `n_samples=1708`.
  - `flatten_eeg()` is used by MSD-DDA.
  - `eeg_to_4d()` plus `covariance_features()` are used by RMETNet.

### MSD-DDA

- Model code: `baseline/MSD-DDA-main/models.py`
- Original utility code: `baseline/MSD-DDA-main/utils.py`
- PATCNet runner: `baseline/MSD-DDA-main/run_stroke_msd_dda.py`
- Fixes applied:
  - Added missing `SLR_layer`, which the original `MSMDAERNet` classifier heads referenced but did not define.
  - Changed `CFE` input from fixed `50` to dynamic `input_dim=channels*samples`.
  - Added configurable dropout, default `0.5`.
  - Fixed returned losses so the third returned loss is `lsd_loss`, not `disc_loss`.
  - Added empty pseudo-label protection for LSD loss.
  - Fixed scalar label handling in `utils.CustomDataset`.
  - Fixed `mmd_linear` for unequal source/target batch sizes.
- Training rule in runner:
  - LOSO target subject is used as target domain; target labels are used only for evaluation/early stopping/checkpoint selection.
  - Source domains are the remaining subjects; one source-specific DSFE/classifier head per source subject.
  - Objective keeps original MSD-DDA structure: source CE with label smoothing + MMD/LSD schedule + FBNM transfer loss.
- Smoke tests passed:
  - XW: `--dataset XW --seed 0 --subjects 1 --epochs 1 --batch-size 40 --smoke --max-source-domains 2`
  - TY: `--dataset TY --seed 0 --subjects 1 --epochs 1 --batch-size 64 --smoke --max-source-domains 2`

### RMETNet

- Model code: `baseline/RMETNet-master/gcn/baseshallow/SLANetMultiLayerRie.py`
- TSLA block: `baseline/RMETNet-master/gcn/baseshallow/TSLANet.py`
- Original MMD loss: `baseline/RMETNet-master/tools/MMDLoss.py`
- Original training utility: `baseline/RMETNet-master/tools/utilstrva.py`
- PATCNet runner: `baseline/RMETNet-master/run_stroke_rmetnet.py`
- Fixes applied:
  - Fixed imports from non-existent `gcn.models.layers` to the actual `gcn.baseshallow.layers` path, with local fallback.
  - Changed ShallowConv feature dimension from fixed `1032` to dynamic inference from `(channels, samples)`.
  - Changed TSLA initialization from fixed `22x1000` to dataset `num_channels` and `n_samples`.
  - Changed unsafe `x.squeeze()` to `x.squeeze(1)` to avoid batch-size-1 dimension loss.
  - Added adaptive pooling in Riemann branch so covariance matrices are valid for `30x30` and `63x63`, not only `22x22`.
  - Replaced CUDA-problematic `torch.abs(complex)` in TSLA with mathematically equivalent `real^2 + imag^2` energy calculation.
  - Fixed early stopping in `tools/utilstrva.py` so `earlystop>0` does not immediately stop after the first epoch.
  - Replaced `np.Inf` with `np.inf` for NumPy compatibility.
- Training rule in runner:
  - LOSO source is all non-target subjects concatenated as labeled source domain.
  - Target subject is used as unlabeled target domain in MMD training; labels are used for evaluation/early stopping/checkpoint selection.
  - Objective keeps original RMETNet DA structure: source `CrossEntropyLoss + MMDLoss(source_feature, target_feature)`.
  - RMETNet input has two branches: raw EEG `(N,1,C,T)` and covariance matrix `(N,C,C)`.
- Smoke tests passed:
  - XW: `--dataset XW --seed 0 --subjects 1 --epochs 1 --batch-size 40 --smoke --max-source-subjects 2`
  - TY: `--dataset TY --seed 0 --subjects 1 --epochs 1 --batch-size 64 --smoke --max-source-subjects 2`

## 2026-08-03 SSAS PATCNet adapter status

Scope: SSAS is now runnable for the new `PATCNet` 0.5-38 Hz XW/TY raw EEG experiments. It no longer depends on SEED/SEED-IV DE-feature loading for these experiments.

### SSAS

- Original model components:
  - `baseline/SSAS/SSAS-raw-main/new_network.py`
  - `baseline/SSAS/SSAS-raw-main/network.py`
- PATCNet runner:
  - `baseline/SSAS/run_stroke_ssas.py`
- Output location:
  - `experiments/SSAS/{dataset}/seed{seed}/targetXX/`
- Fixes applied:
  - Added a raw EEG XW/TY LOSO entrypoint using `baseline/stroke_data.py`.
  - Replaced fixed SEED/SEED-IV subject loops with dataset `sub_list`.
  - Replaced fixed 15-domain/14-source-domain assumptions with dynamic `n_source_domains`.
  - Kept SSAS MLPBase -> bottleneck -> SLR classifier structure.
  - Added source-domain SLR head for SSAS source selection.
  - Added source selection by target-domain source-probability weights; `--selection-top-k 0` keeps all sources with weights.
  - Changed `GaussianNoise` buffers so they follow the active device instead of forcing `.cuda()`.
  - Added configurable dropout; unified default is `0.5`.
  - Removed the unused `Linear(input_size, input_size)` allocation from original SSAS MLP/DFN paths. This branch is not used in `forward()` and would allocate about 43 GB for TY raw EEG flattened input.
- Training rule in runner:
  - Input is raw EEG signal from the 0.5-38 Hz preprocessed XW/TY folders, flattened only at model input.
  - Per-domain z-score follows the original SSAS convention and does not change the saved preprocessed data.
  - LOSO target subject is the unlabeled target domain during training.
  - Target labels are used only for evaluation, early stopping, and best checkpoint selection.
  - Stage 1 trains class/domain heads and estimates source-domain weights for the target subject.
  - Stage 2 trains source-weighted class loss + adversarial source-domain loss + MMD alignment + SSAS domain-consistency loss.
- Unified formal command shape:
  - XW: `--dataset XW --seed {0..4} --subjects all --epochs 200 --selection-epochs 20 --batch-size 40 --lr 0.001 --dropout 0.5 --patience 30`
  - TY: `--dataset TY --seed {0..4} --subjects all --epochs 200 --selection-epochs 20 --batch-size 64 --lr 0.001 --dropout 0.5 --patience 30`
- Smoke tests passed:
  - XW: `--dataset XW --seed 0 --subjects 1 --epochs 1 --selection-epochs 1 --batch-size 40 --smoke --max-source-domains 2`
  - TY: `--dataset TY --seed 0 --subjects 1 --epochs 1 --selection-epochs 1 --batch-size 64 --smoke --max-source-domains 2`

### Scheduler / summary integration

- Unified launch script now includes SSAS:
  - `scripts/launch_all_comparison_seed0_4.ps1`
- SSAS is no longer written to `blocked_models.json`.
- Full unified queue size is now 120 jobs: 12 models x 2 datasets x 5 seeds.
- Existing result summarizer now reads SSAS target summaries:
  - `scripts/summarize_existing_results.py`
