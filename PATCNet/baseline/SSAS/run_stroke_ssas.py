from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

THIS_DIR = Path(__file__).resolve().parent
BASELINE_ROOT = THIS_DIR.parent
SSAS_RAW_ROOT = THIS_DIR / "SSAS-raw-main"
for path in (BASELINE_ROOT, SSAS_RAW_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from new_network import MLPBase, feat_bottleneck, feat_classifier  # noqa: E402
from stroke_data import flatten_eeg, load_dataset_config, load_loso_subjects  # noqa: E402


class ReverseLayerF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output.neg() * ctx.alpha, None


class StrokeSSAS(nn.Module):
    """PATCNet-compatible SSAS wrapper.

    The network keeps the original SSAS MLPBase -> bottleneck -> SLR classifier
    structure from ``SSAS-raw-main/new_network.py`` and adds a second SLR head
    for source-domain discrimination.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_size: int,
        bottleneck_dim: int,
        n_classes: int,
        n_source_domains: int,
        dropout: float,
        radius: float,
        noise_sigma: float,
    ):
        super().__init__()
        self.netA = MLPBase(
            input_size=input_dim,
            hidden_size=hidden_size,
            dropout=dropout,
            noise_sigma=noise_sigma,
        )
        self.netB = feat_bottleneck(
            hidden_size=hidden_size,
            bottleneck_dim=bottleneck_dim,
            radius=radius,
            dropout=dropout,
        )
        self.netC = feat_classifier(bottleneck_dim=bottleneck_dim, class_num=n_classes)
        self.netD = feat_classifier(bottleneck_dim=bottleneck_dim, class_num=n_source_domains)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.netB(self.netA(x))

    def class_logits(self, features: torch.Tensor) -> torch.Tensor:
        return self.netC(features)

    def domain_logits(self, features: torch.Tensor) -> torch.Tensor:
        return self.netD(features)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.features(x)
        return features, self.class_logits(features), self.domain_logits(features)


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_device(gpu_id: int) -> torch.device:
    if torch.cuda.is_available():
        return torch.device(f"cuda:{gpu_id}")
    return torch.device("cpu")


def domain_z_score(data: np.ndarray) -> np.ndarray:
    """Match the original SSAS per-domain z-score convention."""
    mean = np.mean(data, axis=0, keepdims=True)
    std = np.std(data, axis=0, keepdims=True)
    return ((mean - data) / (std + 1e-6)).astype(np.float32, copy=False)


def prepare_loso_arrays(
    source_subjects,
    target_data: np.ndarray,
    target_labels: np.ndarray,
    normalize_per_domain: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[int]]:
    source_x: List[np.ndarray] = []
    source_y: List[np.ndarray] = []
    source_d: List[np.ndarray] = []
    source_ids: List[int] = []

    for domain_idx, (subject_id, data, labels) in enumerate(source_subjects):
        source_ids.append(int(subject_id))
        data_in = domain_z_score(data) if normalize_per_domain else data.astype(np.float32, copy=False)
        source_x.append(flatten_eeg(data_in))
        source_y.append(labels.astype(np.int64, copy=False).reshape(-1))
        source_d.append(np.full(labels.shape[0], domain_idx, dtype=np.int64))

    target_in = domain_z_score(target_data) if normalize_per_domain else target_data.astype(np.float32, copy=False)
    return (
        np.concatenate(source_x, axis=0).astype(np.float32, copy=False),
        np.concatenate(source_y, axis=0).astype(np.int64, copy=False),
        np.concatenate(source_d, axis=0).astype(np.int64, copy=False),
        flatten_eeg(target_in).astype(np.float32, copy=False),
        target_labels.astype(np.int64, copy=False).reshape(-1),
        source_ids,
    )


def make_source_loader(
    data: np.ndarray,
    labels: np.ndarray,
    domain_labels: np.ndarray,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(data.astype(np.float32, copy=False)),
        torch.from_numpy(labels.astype(np.int64, copy=False)),
        torch.from_numpy(domain_labels.astype(np.int64, copy=False)),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=len(dataset) > batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def make_target_loader(
    data: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    drop_last_train: bool = False,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(data.astype(np.float32, copy=False)),
        torch.from_numpy(labels.astype(np.int64, copy=False)),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last_train and len(dataset) > batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def next_from(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def gaussian_kernel(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    n_samples = int(source.size(0)) + int(target.size(0))
    total = torch.cat([source, target], dim=0)
    total0 = total.unsqueeze(0).expand(total.size(0), total.size(0), total.size(1))
    total1 = total.unsqueeze(1).expand(total.size(0), total.size(0), total.size(1))
    l2_distance = ((total0 - total1) ** 2).sum(2)
    if fix_sigma is None:
        denom = max(n_samples * n_samples - n_samples, 1)
        bandwidth = torch.sum(l2_distance.detach()) / denom
    else:
        bandwidth = torch.as_tensor(fix_sigma, device=source.device, dtype=source.dtype)
    bandwidth = torch.clamp(bandwidth, min=1e-6)
    bandwidth = bandwidth / (kernel_mul ** (kernel_num // 2))
    bandwidth_list = [bandwidth * (kernel_mul**i) for i in range(kernel_num)]
    return sum(torch.exp(-l2_distance / bw) for bw in bandwidth_list)


def marginal_mmd(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    n_source = int(source.size(0))
    kernels = gaussian_kernel(source, target, kernel_mul=kernel_mul, kernel_num=kernel_num, fix_sigma=fix_sigma)
    xx = kernels[:n_source, :n_source].mean()
    yy = kernels[n_source:, n_source:].mean()
    xy = kernels[:n_source, n_source:].mean()
    yx = kernels[n_source:, :n_source].mean()
    return xx + yy - xy - yx


def entropy_loss(logits: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits, dim=1)
    return (-probs * torch.log(probs + 1e-8)).sum(dim=1).mean()


def discrepancy(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(F.softmax(logits_a, dim=1) - F.softmax(logits_b, dim=1)))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, loss: float, n_classes: int) -> Dict[str, float]:
    metrics = {
        "acc": float((y_true == y_pred).mean() * 100.0) if len(y_true) else 0.0,
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.0,
        "auc": float("nan"),
        "loss": float(loss),
        "correct": int((y_true == y_pred).sum()),
        "total": int(len(y_true)),
    }
    try:
        if n_classes == 2 and len(np.unique(y_true)) > 1:
            metrics["auc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
        elif len(np.unique(y_true)) > 1:
            metrics["auc"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    except Exception:
        metrics["auc"] = float("nan")
    return metrics


@torch.no_grad()
def evaluate(model: StrokeSSAS, loader: DataLoader, device: torch.device, n_classes: int) -> Dict[str, float]:
    model.eval()
    y_true: List[np.ndarray] = []
    y_pred: List[np.ndarray] = []
    y_prob: List[np.ndarray] = []
    loss_sum = 0.0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True).float()
        y = y.to(device, non_blocking=True).long().view(-1)
        features = model.features(x)
        logits = model.class_logits(features)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        total += y.numel()
        probs = F.softmax(logits, dim=1)
        y_true.append(y.detach().cpu().numpy())
        y_pred.append(logits.argmax(dim=1).detach().cpu().numpy())
        y_prob.append(probs.detach().cpu().numpy())

    yt = np.concatenate(y_true, axis=0)
    yp = np.concatenate(y_pred, axis=0)
    yp_prob = np.concatenate(y_prob, axis=0)
    return compute_metrics(yt, yp, yp_prob, loss_sum / max(total, 1), n_classes)


@torch.no_grad()
def estimate_domain_weights(model: StrokeSSAS, target_loader: DataLoader, device: torch.device, n_source_domains: int) -> np.ndarray:
    model.eval()
    total_prob = torch.zeros(n_source_domains, device=device)
    total_count = 0
    for x, _ in target_loader:
        x = x.to(device, non_blocking=True).float()
        features = model.features(x)
        probs = F.softmax(model.domain_logits(features), dim=1)
        total_prob += probs.sum(dim=0)
        total_count += probs.size(0)
    weights = (total_prob / max(total_count, 1)).detach().cpu().numpy()
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        weights = np.ones(n_source_domains, dtype=np.float32) / n_source_domains
    else:
        weights = weights / weights.sum()
    return weights.astype(np.float32, copy=False)


def apply_source_selection(weights: np.ndarray, top_k: int) -> np.ndarray:
    selected = weights.astype(np.float32, copy=True)
    if top_k > 0 and top_k < len(selected):
        mask = np.zeros_like(selected)
        keep = np.argsort(-selected)[:top_k]
        mask[keep] = 1.0
        selected *= mask
    selected = np.maximum(selected, 1e-6)
    selected /= selected.sum()
    return selected


def train_selection_stage(
    args,
    model: StrokeSSAS,
    source_loader: DataLoader,
    target_loader: DataLoader,
    device: torch.device,
) -> List[Dict[str, float]]:
    criterion_class = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    criterion_domain = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    target_iter = iter(target_loader)
    rows = []

    for epoch in range(1, args.selection_epochs + 1):
        model.train()
        losses: List[float] = []
        class_losses: List[float] = []
        domain_losses: List[float] = []
        mmd_losses: List[float] = []
        for batch_idx, (xs, ys, ds) in enumerate(source_loader):
            (xt, _), target_iter = next_from(target_iter, target_loader)
            xs = xs.to(device, non_blocking=True).float()
            ys = ys.to(device, non_blocking=True).long().view(-1)
            ds = ds.to(device, non_blocking=True).long().view(-1)
            xt = xt.to(device, non_blocking=True).float()

            src_features = model.features(xs)
            tgt_features = model.features(xt)
            src_class_logits = model.class_logits(src_features)
            src_domain_logits = model.domain_logits(src_features)

            class_loss = criterion_class(src_class_logits, ys)
            domain_loss = criterion_domain(src_domain_logits, ds)
            mmd_loss = marginal_mmd(src_features, tgt_features)
            total_loss = class_loss + domain_loss + args.mmd_weight * mmd_loss

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()

            losses.append(float(total_loss.detach().cpu()))
            class_losses.append(float(class_loss.detach().cpu()))
            domain_losses.append(float(domain_loss.detach().cpu()))
            mmd_losses.append(float(mmd_loss.detach().cpu()))
            if args.smoke and batch_idx >= 0:
                break

        row = {
            "selection_epoch": epoch,
            "selection_total_loss": float(np.mean(losses)),
            "selection_class_loss": float(np.mean(class_losses)),
            "selection_domain_loss": float(np.mean(domain_losses)),
            "selection_mmd_loss": float(np.mean(mmd_losses)),
        }
        rows.append(row)
        if epoch == 1 or epoch == args.selection_epochs or epoch % args.log_interval == 0:
            print(
                f"[SSAS][selection] epoch={epoch:03d} "
                f"loss={row['selection_total_loss']:.4f} "
                f"class={row['selection_class_loss']:.4f} "
                f"domain={row['selection_domain_loss']:.4f}",
                flush=True,
            )
    return rows


def train_adaptation_stage(
    args,
    cfg: Dict,
    model: StrokeSSAS,
    selector_domain: nn.Module,
    source_loader: DataLoader,
    target_train_loader: DataLoader,
    target_eval_loader: DataLoader,
    domain_weights: np.ndarray,
    device: torch.device,
    output_dir: Path,
    target_subject: int,
    source_ids: Sequence[int],
) -> Tuple[List[Dict], Dict]:
    criterion_class = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing, reduction="none")
    criterion_domain = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    target_iter = iter(target_train_loader)
    domain_weights_tensor = torch.from_numpy(domain_weights).to(device=device, dtype=torch.float32)
    rows: List[Dict] = []
    best = {
        "acc": -1.0,
        "epoch": 0,
        "loss": float("inf"),
        "f1": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "kappa": 0.0,
        "auc": float("nan"),
    }
    patience_counter = 0

    selector_domain.eval()
    for p in selector_domain.parameters():
        p.requires_grad_(False)

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: List[float] = []
        cls_losses: List[float] = []
        domain_losses: List[float] = []
        mmd_losses: List[float] = []
        consistency_losses: List[float] = []
        entropy_losses: List[float] = []

        if args.gamma < 0:
            p = float(epoch - 1) / max(args.epochs, 1)
            gamma = 2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0
        else:
            gamma = args.gamma

        for batch_idx, (xs, ys, ds) in enumerate(source_loader):
            (xt, _), target_iter = next_from(target_iter, target_train_loader)
            xs = xs.to(device, non_blocking=True).float()
            ys = ys.to(device, non_blocking=True).long().view(-1)
            ds = ds.to(device, non_blocking=True).long().view(-1)
            xt = xt.to(device, non_blocking=True).float()

            src_features = model.features(xs)
            tgt_features = model.features(xt)
            src_class_logits = model.class_logits(src_features)
            tgt_class_logits = model.class_logits(tgt_features)

            sample_weights = domain_weights_tensor[ds]
            class_loss_vec = criterion_class(src_class_logits, ys)
            class_loss = (class_loss_vec * sample_weights / (sample_weights.mean().detach() + 1e-8)).mean()

            reversed_src_features = ReverseLayerF.apply(src_features, gamma)
            src_domain_logits = model.domain_logits(reversed_src_features)
            domain_loss = criterion_domain(src_domain_logits, ds)
            mmd_loss = marginal_mmd(src_features, tgt_features)

            selector_logits = selector_domain(src_features)
            same_domain_loss = discrepancy(src_domain_logits, selector_logits)
            tgt_entropy_loss = entropy_loss(tgt_class_logits)

            total_loss = (
                class_loss
                + args.domain_loss_weight * domain_loss
                + args.mmd_weight * mmd_loss
                + args.consistency_weight * same_domain_loss
                + args.entropy_weight * tgt_entropy_loss
            )

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()

            losses.append(float(total_loss.detach().cpu()))
            cls_losses.append(float(class_loss.detach().cpu()))
            domain_losses.append(float(domain_loss.detach().cpu()))
            mmd_losses.append(float(mmd_loss.detach().cpu()))
            consistency_losses.append(float(same_domain_loss.detach().cpu()))
            entropy_losses.append(float(tgt_entropy_loss.detach().cpu()))
            if args.smoke and batch_idx >= 0:
                break

        metrics = evaluate(model, target_eval_loader, device, int(cfg["n_classes"]))
        row = {
            "epoch": epoch,
            "target_subject": target_subject,
            "acc": metrics["acc"],
            "f1": metrics["f1"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "kappa": metrics["kappa"],
            "auc": metrics["auc"],
            "correct": metrics["correct"],
            "total": metrics["total"],
            "eval_loss": metrics["loss"],
            "train_total_loss": float(np.mean(losses)),
            "train_class_loss": float(np.mean(cls_losses)),
            "train_domain_loss": float(np.mean(domain_losses)),
            "train_mmd_loss": float(np.mean(mmd_losses)),
            "train_consistency_loss": float(np.mean(consistency_losses)),
            "train_entropy_loss": float(np.mean(entropy_losses)),
            "gamma": gamma,
        }
        rows.append(row)

        improved = metrics["acc"] > best["acc"]
        if improved:
            best = {
                "acc": metrics["acc"],
                "epoch": epoch,
                "loss": metrics["loss"],
                "f1": metrics["f1"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "kappa": metrics["kappa"],
                "auc": metrics["auc"],
            }
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "dataset": cfg["dataset"],
                    "model": "SSAS",
                    "seed": args.seed,
                    "target_subject": target_subject,
                    "source_subjects": list(source_ids),
                    "domain_weights": domain_weights.tolist(),
                    "epoch": epoch,
                    "best": best,
                    "config": cfg,
                    "args": vars(args),
                },
                output_dir / "best.pt",
            )
        else:
            patience_counter += 1

        if epoch == 1 or epoch % args.log_interval == 0 or improved:
            print(
                f"[SSAS][{cfg['dataset']}][seed={args.seed}][target={target_subject:02d}] "
                f"epoch={epoch:03d} acc={metrics['acc']:.2f} "
                f"best={best['acc']:.2f}@{best['epoch']} loss={row['train_total_loss']:.4f}",
                flush=True,
            )

        if args.smoke:
            break
        if patience_counter >= args.patience:
            print(
                f"[SSAS][{cfg['dataset']}][seed={args.seed}][target={target_subject:02d}] "
                f"early_stop epoch={epoch} best={best['acc']:.2f}@{best['epoch']}",
                flush=True,
            )
            break

    return rows, best


def train_one_target(args, target_subject: int) -> Dict:
    cfg, source_subjects, (_, target_data, target_labels) = load_loso_subjects(args.dataset, target_subject)
    if args.max_source_domains is not None:
        source_subjects = source_subjects[: args.max_source_domains]
    if not source_subjects:
        raise ValueError("SSAS needs at least one source subject.")

    batch_size = args.batch_size or int(cfg.get("batch_size", 40))
    eval_batch_size = args.eval_batch_size or batch_size
    device = select_device(args.gpu_id)
    n_classes = int(cfg["n_classes"])
    input_dim = int(cfg["n_channels"]) * int(cfg["n_samples"])
    n_source_domains = len(source_subjects)

    source_x, source_y, source_d, target_x, target_y, source_ids = prepare_loso_arrays(
        source_subjects,
        target_data,
        target_labels,
        normalize_per_domain=args.normalize_per_domain,
    )
    source_loader = make_source_loader(source_x, source_y, source_d, batch_size, shuffle=True, num_workers=args.num_workers)
    target_train_loader = make_target_loader(
        target_x,
        target_y,
        batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last_train=True,
    )
    target_eval_loader = make_target_loader(target_x, target_y, eval_batch_size, shuffle=False, num_workers=args.num_workers)

    model = StrokeSSAS(
        input_dim=input_dim,
        hidden_size=args.hidden_size,
        bottleneck_dim=args.bottleneck_dim,
        n_classes=n_classes,
        n_source_domains=n_source_domains,
        dropout=args.dropout,
        radius=args.radius,
        noise_sigma=args.noise_sigma,
    ).to(device)

    output_dir = Path(args.output_dir) / cfg["dataset"] / f"seed{args.seed}" / f"target{target_subject:02d}"
    output_dir.mkdir(parents=True, exist_ok=True)

    selection_rows = train_selection_stage(args, model, source_loader, target_train_loader, device)
    raw_domain_weights = estimate_domain_weights(model, target_eval_loader, device, n_source_domains)
    domain_weights = apply_source_selection(raw_domain_weights, args.selection_top_k)
    selector_domain = copy.deepcopy(model.netD).to(device)

    ranked = sorted(zip(source_ids, domain_weights.tolist()), key=lambda item: item[1], reverse=True)
    print(
        f"[SSAS][{cfg['dataset']}][seed={args.seed}][target={target_subject:02d}] "
        f"source_selection={[(sid, round(w, 4)) for sid, w in ranked[: min(5, len(ranked))]]}",
        flush=True,
    )

    rows, best = train_adaptation_stage(
        args,
        cfg,
        model,
        selector_domain,
        source_loader,
        target_train_loader,
        target_eval_loader,
        domain_weights,
        device,
        output_dir,
        target_subject,
        source_ids,
    )

    with (output_dir / "selection.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(selection_rows[0].keys()))
        writer.writeheader()
        writer.writerows(selection_rows)
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "dataset": cfg["dataset"],
        "model": "SSAS",
        "seed": args.seed,
        "target_subject": target_subject,
        "best": best,
        "epochs_ran": len(rows),
        "selection_epochs_ran": len(selection_rows),
        "batch_size": batch_size,
        "lr": args.lr,
        "dropout": args.dropout,
        "patience": args.patience,
        "source_subjects": list(source_ids),
        "domain_weights": {str(sid): float(weight) for sid, weight in zip(source_ids, domain_weights)},
        "raw_domain_weights": {str(sid): float(weight) for sid, weight in zip(source_ids, raw_domain_weights)},
        "selection_top_k": args.selection_top_k,
        "normalize_per_domain": args.normalize_per_domain,
        "input": "raw_eeg_flattened",
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return {"target_subject": target_subject, **best, "epochs_ran": len(rows)}


def parse_subjects(raw: Optional[str], dataset: str) -> List[int]:
    cfg = load_dataset_config(dataset)
    if raw is None or raw.strip().lower() == "all":
        return [int(s) for s in cfg["sub_list"]]
    return [int(x) for x in raw.replace(",", " ").split()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SSAS on PATCNet XW/TY raw-EEG LOSO data.")
    parser.add_argument("--dataset", default="XW", choices=["XW", "TY", "XW_30Chs_0p5_38hz", "TY_250hz_new_full_0p5_38hz"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--subjects", default=None, help="Target subject list, e.g. '1 2 3' or 'all'.")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--selection-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--hidden-size", type=int, default=320)
    parser.add_argument("--bottleneck-dim", type=int, default=128)
    parser.add_argument("--radius", type=float, default=10.0)
    parser.add_argument("--noise-sigma", type=float, default=1.0)
    parser.add_argument("--mmd-weight", type=float, default=0.5)
    parser.add_argument("--domain-loss-weight", type=float, default=1.0)
    parser.add_argument("--consistency-weight", type=float, default=1.0)
    parser.add_argument("--entropy-weight", type=float, default=0.0)
    parser.add_argument("--gamma", type=float, default=1.0, help="GRL coefficient; use negative for DANN-style schedule.")
    parser.add_argument("--selection-top-k", type=int, default=0, help="0 keeps all source domains with SSAS weights.")
    parser.add_argument("--max-source-domains", type=int, default=None, help="Debug/smoke-test only; full runs leave unset.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--output-dir", default=str(BASELINE_ROOT.parent / "experiments" / "SSAS"))
    parser.add_argument("--normalize-per-domain", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    setup_seed(args.seed)
    subjects = parse_subjects(args.subjects, args.dataset)
    if args.smoke:
        subjects = subjects[:1]
        args.epochs = min(args.epochs, 1)
        args.selection_epochs = min(args.selection_epochs, 1)

    results = [train_one_target(args, int(subject)) for subject in subjects]
    mean_acc = float(np.mean([r["acc"] for r in results])) if results else float("nan")
    std_acc = float(np.std([r["acc"] for r in results])) if results else float("nan")
    print(
        f"[SSAS] done dataset={load_dataset_config(args.dataset)['dataset']} "
        f"seed={args.seed} targets={len(results)} mean_acc={mean_acc:.2f} std_acc={std_acc:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
