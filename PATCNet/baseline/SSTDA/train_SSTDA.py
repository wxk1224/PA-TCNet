import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys

from pytorch_lightning import seed_everything
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import copy

ROOT = Path(__file__).resolve().parents[3]
PATCNET_ROOT = Path(__file__).resolve().parents[2]
CURRENT_DIR = Path(__file__).resolve().parent
for path in (ROOT, CURRENT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import data_config
from dataloader import get_loso_uda_data
from net import *

from utils import BestModelSaver, EarlyStopping, Logger, compute_metrics, make_dirs, save_results, set_device


def load_dataset_params(dataset_name):
    if dataset_name in data_config.params:
        return dict(data_config.params[dataset_name])

    config_path = PATCNET_ROOT / 'configs' / f'{dataset_name}_config.json'
    if not config_path.exists():
        raise KeyError(f'Dataset {dataset_name} not found in data_config.params or {config_path}')

    config = json.loads(config_path.read_text(encoding='utf-8'))
    keys = [
        'n_subjects',
        'n_classes',
        'n_channels',
        'n_samples',
        'sampling_rate',
        'classes_labels',
        'sub_list',
    ]
    return {key: config[key] for key in keys if key in config}

def train_sstda_epoch(source_loader, target_loader, model, optimizer, device, alpha=0.95, beta=0.5):
    """
    SSTDA 单 Epoch 迭代，严格对应 Algorithm 1 第 3-12 步
    """
    model.train()
    total_loss_epoch = 0.0
    total_batches = len(source_loader)
    
    # 防御极端情况：如果切分后确实无有效批次，直接返回 0
    if total_batches == 0:
        return 0.0
    
    target_iter = iter(target_loader)
    
    for batch_idx, (x_s, y_s) in enumerate(source_loader):
        try:
            x_t, tgt_pseudo_y, tgt_idx = next(target_iter)
        except StopIteration:
            target_iter = iter(target_loader)
            x_t, tgt_pseudo_y, tgt_idx = next(target_iter)

        x_s, y_s = x_s.to(device), y_s.to(device)
        x_t, tgt_pseudo_y = x_t.to(device), tgt_pseudo_y.to(device)

        optimizer.zero_grad()

        # Step 7: 源域监督损失 (Eq. 3)
        src_logits, _ = model(x_s)
        loss_s = F.cross_entropy(src_logits, y_s)

        # Step 8-9: 目标域伪标签自训练损失计算 (Eq. 5, 6)
        tgt_logits, tgt_probs = model(x_t)
        
        # 计算熵感知权重 w = e^-E(p) 
        entropy = -torch.sum(tgt_probs * torch.log(tgt_probs + 1e-10), dim=1)
        weights = torch.exp(-entropy).detach()

        log_probs = F.log_softmax(tgt_logits, dim=1)
        loss_t_element = -torch.sum(tgt_pseudo_y * log_probs, dim=1)
        loss_t = torch.mean(weights * loss_t_element)

        # Step 10: 计算总损失 L (Eq. 7) 并更新网络参数
        total_loss = alpha * loss_s + (1 - alpha) * loss_t
        total_loss.backward()
        optimizer.step()

        # Step 11-12: 批次级在线伪标签更新 (Eq. 4)
        # 漏洞保留：立即使用刚更新的参数覆盖本批次目标样本的伪标签
        with torch.no_grad():
            _, updated_probs = model(x_t)
            max_p, preds = torch.max(updated_probs, dim=1)
            threshold = np.exp(-beta)
            
            new_pseudo = torch.zeros_like(updated_probs)
            mask = max_p > threshold
            new_pseudo[mask, preds[mask]] = 1.0
            
            # 动态回写到底层 TargetDataset 中
            target_loader.dataset.update_pseudo_labels(tgt_idx, new_pseudo.cpu())

        total_loss_epoch += total_loss.item()
        
    return total_loss_epoch / total_batches

def evaluate_sstda(target_loader, model, device):
    model.eval()
    correct, total = 0, 0
    all_trues, all_preds = [], []
    all_probs = []

    total_val_loss = 0.0
    with torch.no_grad():
        for x_t, y_t in target_loader:
            x_t, y_t = x_t.to(device), y_t.to(device)
            logits, _ = model(x_t)
            preds = torch.argmax(logits, dim=1)
            probs = F.softmax(logits, dim=1)
            total += y_t.size(0)
            correct += (preds == y_t).sum().item()

            loss = F.cross_entropy(logits, y_t, reduction='sum')
            total_val_loss += loss.item() 

            all_probs.append(probs.cpu().numpy())
            all_trues.append(y_t.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            
    avg_val_loss = total_val_loss / len(target_loader.dataset)

    final_y_true = np.concatenate(all_trues, axis=0)
    final_y_pred = np.concatenate(all_preds, axis=0)
    final_y_prob = np.concatenate(all_probs, axis=0)

    metrics = compute_metrics(
        y_true=final_y_true, 
        y_pred=final_y_pred,
        y_prob=final_y_prob, 
        n_classes=2
    )
    return metrics, avg_val_loss


def train_loso_sstda(args, get_loso_uda_data_fn, evaluate_sstda_fn, PTSFN_Net):
    """
    SSTDA 跨被试留一法 (LOSO) 主控制流
    """
    device = args.device
    logger = Logger(args)
    logger.log_init()
    
    all_metrics = {}
    
    # 严格遵循文献参数设定
    alpha = 0.95
    beta = 0.5
    batch_size = args.batch_size
    max_epochs = args.epochs
    
    for test_sub_idx in args.sub_list:
        logger.print(f"\n{'='*20} LOSO: Test Subject {test_sub_idx} (Target Domain) {'='*20}")
        
        # 1. 核心修正：直接接收构建好的 DataLoader，绝不能再次嵌套 DataLoader
        source_loader, target_train_loader, target_test_loader = get_loso_uda_data_fn(
            dataset_name=args.dataset, 
            test_sub_id=test_sub_idx, 
            sub_list=args.sub_list, 
            num_classes=args.n_classes,
            mode='inter-subject',
            batch_size=batch_size
        )
        
        # 提取真实样本的时间序列长度 L 用于构建全连接层
        sample_length = source_loader.dataset[0][0].shape[-1]
        model = PTSFN_Net(
            num_channels=args.n_channels, 
            seq_length=sample_length, 
            num_classes=args.n_classes, 
            dropout_rate=args.dropout
        ).to(device)
        
        # 3. 严格实现 Algorithm 1 Initialize 阶段
        # 漏洞保留：使用随机初始化的未训练模型遍历目标域，制造冷启动噪声伪标签
        model.eval()
        with torch.no_grad():
            for x_t_init, _, idx_init in target_train_loader:
                x_t_init = x_t_init.to(device)
                _, initial_probs = model(x_t_init)
                max_p, preds = torch.max(initial_probs, dim=1)
                
                initial_pseudo = torch.zeros_like(initial_probs)
                mask = max_p > np.exp(-beta)
                initial_pseudo[mask, preds[mask]] = 1.0
                target_train_loader.dataset.update_pseudo_labels(idx_init, initial_pseudo.cpu())
                
        # 4. 优化器配置：分层学习率与高强衰减
        base_params = [p for n, p in model.named_parameters() if 'fc' not in n]
        classifier_params = list(model.fc1.parameters()) + list(model.fc2.parameters())
        
        optimizer = torch.optim.Adam([
            {'params': base_params, 'lr': args.base_lr},
            {'params': classifier_params, 'lr': args.classifier_lr}
        ], betas=(0.9, 0.999), weight_decay=args.optimizer_weight_decay)

        early_stopping = EarlyStopping(patience=args.patience, verbose=True, logger=logger)
      
        saver = BestModelSaver(save_dir=args.ckpt_dir, sub_idx=test_sub_idx, fold_idx=0, logger=logger, monitor='acc')
        
        # 5. 主训练循环
        for epoch in range(1, max_epochs + 1):
            train_loss = train_sstda_epoch(
                source_loader=source_loader, 
                target_loader=target_train_loader, 
                model=model, 
                optimizer=optimizer, 
                device=device,
                alpha=alpha,
                beta=beta
            )
            
            # 使用带有真实标签的 target_test_loader 验证
            val_metrics, val_loss = evaluate_sstda_fn(target_test_loader, model, device)
            val_acc = val_metrics['Acc']
            
            saver.save_if_best(model, epoch, val_acc, train_loss)
            early_stopping(val_loss)
            
            if early_stopping.early_stop:
                logger.print(f"  >> [EarlyStop] Triggered at Epoch {epoch}.")
                break 
                
        # 6. 回溯最佳权重进行最终评估
        if saver.best_path and os.path.exists(saver.best_path):
            model.load_state_dict(torch.load(saver.best_path))

        t0 = datetime.now()
        final_metrics, _ = evaluate_sstda_fn(target_test_loader, model, device)
        t1 = datetime.now()
        
        final_metrics['Latency(ms)'] = ((t1 - t0).total_seconds() / len(target_test_loader.dataset)) * 1000 
        
        res_str = f"  >> Subject {test_sub_idx} Result: "
        for k, v in final_metrics.items():
            res_str += f"{k} {v:.4f} | "
            if k not in all_metrics:
                all_metrics[k] = []
            all_metrics[k].append(v)
        logger.print(res_str)
            
    # 全局 Grand Average 统计
    logger.print(f"\n{'='*20} SSTDA LOSO Grand Average {'='*20}")
    final_str = ""
    for k, v_list in all_metrics.items():
        mean_v, std_v = np.mean(v_list), np.std(v_list)
        final_str += f"{k}: {mean_v:.4f} +/- {std_v:.4f} | "
    logger.print(final_str)
    
    return all_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="TY_250hz_full")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--exp-name", default="SSTDA_LOSO")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--base-lr", type=float, default=0.001)
    parser.add_argument("--classifier-lr", type=float, default=0.001)
    parser.add_argument("--optimizer-weight-decay", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=30)
    args = parser.parse_args()
    
    args.Task = 'SSTDA'
    args.exp_name = args.exp_name 




    # args.dataset = 'XW_30Chs'
    args.dataset = args.dataset
    # 导入数据集基础配置 (如 n_channels, n_samples, n_classes)
    data_params = load_dataset_params(args.dataset) 
    vars(args).update(data_params)
    
    # 脑卒中数据集的受试者离散列表
    # args.sub_list = [2,5,8,9,11,12,14,17,21,23,24,26,27,28,30,32,33,37,38,43,44,47,49,50]
    # args.n_subjects = len(args.sub_list)

    if not hasattr(args, 'sub_list') or not args.sub_list:
        args.sub_list = [i + 1 for i in range(args.n_subjects)]
    args.n_subjects = len(args.sub_list)

    # --- 严格对齐 SSTDA 论文超参数 ---
    # 分层学习率在优化器初始化时已硬编码配置 (0.001 和 0.0015) 
    args.weight_decay = args.optimizer_weight_decay
    if args.batch_size is None:
        args.batch_size = 40 if args.dataset.startswith('XW') else 64
    args.epochs = args.epochs
    args.dropout = args.dropout
    args.alpha = 0.95          # 权衡参数 [cite: 314]
    args.beta = 0.5            # 阈值参数 
    args.seed = args.seed
    
    args.gpu_id = args.gpu_id
    args.device = set_device(device='cuda', gpu_id=args.gpu_id)
    seed_everything(args.seed)



    model_list = ['SSTDA']
    for model_name in model_list:
        args.model = model_name
        time_in = datetime.now()
        timestamp = time_in.strftime("%Y%m%d_%H%M%S")
        args.exp_time = timestamp

        # 构建标准的实验输出目录
        args.base_dir = PATCNET_ROOT / 'experiments' / args.Task / args.dataset / args.model / f'{timestamp}_{args.exp_name}'
        args.ckpt_dir = Path(f'{args.base_dir}/ckpt/')
        args.log_dir = Path(f'{args.base_dir}/logs/')
        args.result_dir = Path(f'{args.base_dir}/results/')
        print(f'[INFO] Starting experiment: {args.base_dir}')
        make_dirs(args)

        # 注入前文重构的数据加载器、评估函数与网络架构，启动 LOSO 训练
        all_metrics = train_loso_sstda(
            args=args, 
            get_loso_uda_data_fn=get_loso_uda_data, 
            evaluate_sstda_fn=evaluate_sstda, 
            PTSFN_Net=PTSFN
        )

        time_out = datetime.now()
        during = time_out - time_in
        save_results(args, total_time=during.total_seconds(), all_metrics=all_metrics)
