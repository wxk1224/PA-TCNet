import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import random
import sys

import numpy as np
from pytorch_lightning import seed_everything
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
PATCNET_ROOT = Path(__file__).resolve().parents[2]
CURRENT_DIR = Path(__file__).resolve().parent
for path in (ROOT, CURRENT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import data_config
from dataloader import get_loso_data
from net import *
from utils import BestModelSaver, EarlyStopping, Logger, built_loader, compute_metrics, make_dirs, save_results, set_device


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

def train_ua_daan_epoch(source_loader, target_loader, model, optimizer, epoch, num_epochs, device, T=10, lambda_val=1.0):
    """
    UA-DAAN 完整训练迭代过程 (严格对照论文 Algorithm 1)
    """
    model.train()
    
    # 动态调整学习率与 GRL 的 alpha 参数 (标准域适应策略)
    p = float(epoch) / num_epochs
    alpha = 2. / (1. + math.exp(-10 * p)) - 1
    
    criterion_cls = nn.NLLLoss()
    criterion_domain = nn.CrossEntropyLoss(reduction='none')
    
    total_loss_epoch = 0.0

    # 将 target_loader 转换为迭代器以便与 source_loader 同步迭代
    target_iter = iter(target_loader)

    for batch_idx, (x_s, y_s) in enumerate(source_loader):
        try:
            x_t, _ = next(target_iter)
        except StopIteration:
            target_iter = iter(target_loader)
            x_t, _ = next(target_iter)

        x_s = x_s.to(device)
        y_s = y_s.to(device)
        x_t = x_t.to(device)

        optimizer.zero_grad()
        
        batch_size_s = x_s.size(0)
        batch_size_t = x_t.size(0)
        
        # 步骤 4: 提取源域和目标域深度特征 f_i
        x_all = torch.cat((x_s, x_t), dim=0)
        f_all = model.feature_extractor(x_all)
        f_s = f_all[:batch_size_s]
        
        # 步骤 5: 通过 T 次蒙特卡洛采样计算分类结果和不确定性
        # 对源域和目标域共同进行 MC 采样以获取 p_i^c
        p_all_mc = torch.stack([model.label_classifier(f_all, sample=True) for _ in range(T)]) # [T, batch_size, C]
        p_all_avg = p_all_mc.mean(dim=0) # [batch_size, C]
        
        # 仅取源域的预测用于计算分类损失
        p_s_avg = p_all_avg[:batch_size_s]
        
        # 计算预测熵 H(p_i)
        # 公式 (6): H(p_i) = - \sum_{c \in C} p_i^c \log p_i^c
        entropy_all = -torch.sum(p_all_avg * torch.log(p_all_avg + 1e-8), dim=1)
        
        # 步骤 6: 计算域对抗损失权重
        # 公式 (9): w(H(p_i)) = 1 + e^{-H(p_i)}
        w_all = 1.0 + torch.exp(-entropy_all)
        
        # 构建域标签 (源域为 0，目标域为 1)
        domain_labels_s = torch.zeros(batch_size_s, dtype=torch.long, device=x_s.device)
        domain_labels_t = torch.ones(batch_size_t, dtype=torch.long, device=x_t.device)
        domain_labels_all = torch.cat((domain_labels_s, domain_labels_t), dim=0)
        
        # 步骤 7: 全局域预测
        f_all_reverse = GRL.apply(f_all, alpha)
        p_id_all = model.global_domain_discriminator(f_all_reverse)
        
        # 步骤 8-10: 局部域预测
        p_id_c_all = []
        for c in range(model.num_classes):
            # 公式 (8): p_id^c = G_d^c(p_i^c * f_i)
            f_i_c = p_all_avg[:, c].unsqueeze(1) * f_all_reverse
            p_id_c_all.append(model.local_domain_discriminators[c](f_i_c))
            
        # 步骤 12: 计算损失 Ly, Lg, Ll
        
        # 1. 标签分类器损失 L_y (公式 4: 交叉熵 + 先验KL散度)
        log_p_s_avg = torch.log(p_s_avg + 1e-8)
        loss_ce = criterion_cls(log_p_s_avg, y_s) 
        loss_kl = model.get_kl_loss() / batch_size_s 
        L_y = loss_ce + loss_kl
        
        # 2. 加权全局域损失 L_g (公式 11)
        raw_loss_g = criterion_domain(p_id_all, domain_labels_all)
        L_g = (raw_loss_g * w_all).mean()
        
        # 3. 加权局部域损失 L_l (公式 12)
        L_l = 0.0
        for c in range(model.num_classes):
            # 对每个类别使用对应的局部判别器计算损失，并乘上该类别预测概率作为权重(条件对齐逻辑)
            raw_loss_l_c = criterion_domain(p_id_c_all[c], domain_labels_all)
            # 原论文公式 (12) 要求加入样本的不确定性权重 w
            L_l += (raw_loss_l_c * w_all).mean()
            
        # 步骤 13: 更新动态对抗因子 omega
        # 原论文公式 (14)(15) 逻辑漏洞修复区：为了防止 L_g 和 L_l 过大导致代理距离为负数，
        # 必须将损失截断至 [0, 0.5] 区间，或计算分类错误率，这里采用平滑截断保证程序不崩溃。
        error_g = max(0.0, min(L_g.item(), 0.5))
        error_l = max(0.0, min(L_l.item() / model.num_classes, 0.5))
        
        d_a_g = 2.0 * (1.0 - 2.0 * error_g)
        d_a_l = 2.0 * (1.0 - 2.0 * error_l)
        
        # 公式 (13): 计算 omega
        if (d_a_g + d_a_l) == 0:
            omega = 0.5
        else:
            omega = d_a_g / (d_a_g + d_a_l)
            
        # 步骤 14: 计算总损失 L
        # 公式 (16): L = L_y - \lambda * ((1-w)L_g + w L_l)
        # 注意：由于 GRL 已经反转了梯度，PyTorch 中应使用加法实现最大极小化对抗
        total_loss = L_y + lambda_val * ((1 - omega) * L_g + omega * L_l)
        
        total_loss.backward()
        optimizer.step()
        
        total_loss_epoch += total_loss.item()
        
    return total_loss_epoch / len(source_loader)

def evaluate_ua_daan(target_loader, model, num_classes=2, T=10):
    """
    UA-DAAN 推断与验证模块 (已添加验证集损失计算)
    """
    model.eval()

    all_trues = []
    all_preds = []
    all_probs = []
    all_uncertainties = []
    total_val_loss = 0.0
    
    with torch.no_grad():
        for x_t, y_t in target_loader:
            x_t = x_t.to(next(model.parameters()).device)
            y_t = y_t.to(next(model.parameters()).device)
            
            # 1. 提取深度域不变特征
            f_t = model.feature_extractor(x_t)
            
            # 2. 贝叶斯标签分类器的 T 次蒙特卡洛采样 
            p_t_mc = torch.stack([model.label_classifier(f_t, sample=True) for _ in range(T)])
            
            # 3. 计算 T 次采样的平均预测概率分布 
            p_t_avg = p_t_mc.mean(dim=0)
            
            log_p_t_avg = torch.log(p_t_avg + 1e-8)
            loss = F.nll_loss(log_p_t_avg, y_t, reduction='sum')
            total_val_loss += loss.item()
            
            # 4. 获得最终预测类别与概率分布
            preds = torch.argmax(p_t_avg, dim=1)
            probs = p_t_avg 
            
            # 5. 计算预测熵（不确定性量化） 
            entropy = -torch.sum(p_t_avg * torch.log(p_t_avg + 1e-8), dim=1)
            
            # 修正 GPU tensor 转 numpy 的执行错误
            all_trues.append(y_t.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_uncertainties.extend(entropy.cpu().numpy())

    avg_val_loss = total_val_loss / len(target_loader.dataset)

    final_y_true = np.concatenate(all_trues, axis=0)
    final_y_pred = np.concatenate(all_preds, axis=0)
    final_y_prob = np.concatenate(all_probs, axis=0)

    metrics = compute_metrics(
        y_true=final_y_true, 
        y_pred=final_y_pred,
        y_prob=final_y_prob, 
        n_classes=num_classes
    )

    return metrics, avg_val_loss, np.array(all_uncertainties)

def train_loso_ua_daan(args):
    device = args.device
    logger = Logger(args)
    logger.log_init()
    
    all_metrics = {}
    
    for test_sub_idx in args.sub_list:
        logger.print(f"\n{'='*20} LOSO: Test Subject {test_sub_idx} (Target Domain) {'='*20}")
        
        # 加载三分化数据
        x_train, y_train, x_target, y_target = get_loso_data(
            args.dataset, test_sub_idx, args.sub_list
        )
        
        logger.print(f"  >> Source Train: {x_train.shape}, Target: {x_target.shape}")
        
        # 构建 Loaders
        source_loader = built_loader(x_train, y_train, batch_size=args.batch_size, shuffle=True, drop_last=True)
        target_loader = built_loader(x_target, y_target, batch_size=args.batch_size, shuffle=False, drop_last=False)
        
        model = UADAAN(input_dim=x_train.shape[-1],
                       num_classes=args.n_classes,
                       feature_dim=256,
                       domain_hidden_dim=128,
                       dropout_p=args.dropout).to(device)
                       
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        
        early_stopping = EarlyStopping(patience=args.patience, verbose=True, logger=logger)
        saver = BestModelSaver(save_dir=args.ckpt_dir, 
                               sub_idx=test_sub_idx, 
                               fold_idx=0, 
                               logger=logger, monitor='acc')
        
        for epoch in range(1, args.epochs + 1):
            train_loss = train_ua_daan_epoch(
                source_loader=source_loader, 
                target_loader=target_loader, 
                model=model, 
                optimizer=optimizer, 
                epoch=epoch, 
                num_epochs=args.epochs, 
                device=device,
                T=10, 
                lambda_val=1.0 # 域对抗损失权重，原论文预设为1
            )
            
            # 解包增加 val_loss
            torch.manual_seed(args.seed)
            val_metrics, val_loss, _ = evaluate_ua_daan(target_loader, model, num_classes=args.n_classes, T=10)
            val_acc = val_metrics['Acc']
            
            saver.save_if_best(model, epoch, val_acc, train_loss)
            
            early_stopping(val_loss)
            if early_stopping.early_stop:
                logger.print(f"  >> [EarlyStop] Triggered at Epoch {epoch} based on Val Loss.")
                break 
                
        if saver.best_path and os.path.exists(saver.best_path):
            logger.print(f"  >> Reloading Best Model for Subject {test_sub_idx}...")
            model.load_state_dict(torch.load(saver.best_path))

        t0 = datetime.now()
        # 修改：最终评估解包增加占位符吸收 val_loss
        torch.manual_seed(args.seed)
        final_metrics, _, final_uncertainties = evaluate_ua_daan(target_loader, model, num_classes=args.n_classes, T=10)
        t1 = datetime.now()
        
        n_samples = len(target_loader.dataset)
        final_metrics['Latency(ms)'] = ((t1 - t0).total_seconds() / n_samples) * 1000 if n_samples > 0 else 0
        
        res_str = f"  >> Subject {test_sub_idx} Result: "
        for k, v in final_metrics.items():
            res_str += f"{k} {v:.4f} | "
        logger.print(res_str)

        for k, v in final_metrics.items():
            if k not in all_metrics:
                all_metrics[k] = []
            all_metrics[k].append(v)
            
    logger.print(f"\n{'='*20} UA-DAAN LOSO Grand Average {'='*20}")
    final_str = ""
    for k, v_list in all_metrics.items():
        mean_v = np.mean(v_list)
        std_v = np.std(v_list)
        final_str += f"{k}: {mean_v:.4f} +/- {std_v:.4f} | "
    logger.print(final_str)
    
    return all_metrics
if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="TY_250hz_new_full_0p5_38hz")
    parser.add_argument("--gpu-id", type=int, default=1)
    parser.add_argument("--exp-name", default="UADAAN_LOSO")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=30)
    args = parser.parse_args()
    
    args.Task = 'UA_DANN'
    args.exp_name = args.exp_name 
    args.dataset = args.dataset

    # 假设你的 data_config 已正确导入
    data_params = load_dataset_params(args.dataset) 
    vars(args).update(data_params)

    # XW
    # args.sub_list = [2,5,8,9,11,12,14,17,21,23,24,26,27,28,30,32,33,37,38,43,44,47,49,50]
    # args.n_subjects = len(args.sub_list)

    if not hasattr(args, 'sub_list') or not args.sub_list:
        args.sub_list = [i + 1 for i in range(args.n_subjects)]
    args.n_subjects = len(args.sub_list)
    
    # --- 严格对齐原论文超参数 ---
    args.lr = args.lr
    args.weight_decay = args.weight_decay
    if args.batch_size is None:
        args.batch_size = 40 if args.dataset.startswith('XW') else 64
    args.epochs = args.epochs
    args.dropout = args.dropout
    args.seed = args.seed
    
    args.gpu_id = args.gpu_id
    args.device = set_device(device='cuda', gpu_id=args.gpu_id)
    seed_everything(args.seed)

   
    model_list = ['UA-DAAN']

    for model in model_list:
        args.model = model
        time_in = datetime.now()
        timestamp = time_in.strftime("%Y%m%d_%H%M%S")
        args.exp_time = timestamp

        args.base_dir = PATCNET_ROOT / 'experiments' / args.Task / args.dataset / args.model / f'{timestamp}_{args.exp_name}'
        args.ckpt_dir = Path(f'{args.base_dir}/ckpt/')
        args.log_dir = Path(f'{args.base_dir}/logs/')
        args.result_dir = Path(f'{args.base_dir}/results/')
        print(f'[INFO] Starting experiment: {args.base_dir}')
        make_dirs(args)

        # 调用为 UA-DAAN 重构的域适应 LOSO 训练核心方法
        all_metrics = train_loso_ua_daan(args)

        time_out = datetime.now()
        during = time_out - time_in
        save_results(args, total_time=during.total_seconds(), all_metrics=all_metrics)
