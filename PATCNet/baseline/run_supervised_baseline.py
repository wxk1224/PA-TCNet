from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

BASELINE_ROOT = Path(__file__).resolve().parent
PATCNET_ROOT = BASELINE_ROOT.parent
if str(BASELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(BASELINE_ROOT))

from Conformer import Conformer  # noqa: E402
from DBConformer import DBConformer  # noqa: E402
from EEGNet import EEGNet  # noqa: E402
from IFNet import IFNet  # noqa: E402
from MSCFormer import MSCFormer  # noqa: E402
from ShallowConvNet import ShallowConvNet  # noqa: E402
from SlimSeiz import SlimSeiz  # noqa: E402
from stroke_data import concat_subjects, eeg_to_4d, load_dataset_config, load_loso_subjects  # noqa: E402


@dataclass
class ConformerArgs:
    feature_deep_dim: int


class ShallowConvNetClassifier(nn.Module):
    def __init__(self, n_classes: int, input_ch: int, input_time: int):
        super().__init__()
        self.backbone = ShallowConvNet(n_classes=n_classes, input_ch=input_ch, input_time=input_time)
        self.classifier = nn.Linear(self.backbone.n_outputs, n_classes)

    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)


class ConformerClassifier(nn.Module):
    def __init__(self, n_channels: int, n_samples: int, n_classes: int, dropout: float):
        super().__init__()
        feature_dim = self._infer_feature_dim(n_channels, n_samples)
        self.model = Conformer(
            ConformerArgs(feature_deep_dim=feature_dim),
            emb_size=40,
            depth=6,
            chn=n_channels,
            n_classes=n_classes,
        )
        self._set_dropout(self.model, dropout)

    @staticmethod
    def _infer_feature_dim(n_channels: int, n_samples: int) -> int:
        conv_width = n_samples - 25 + 1
        pooled_width = (conv_width - 75) // 15 + 1
        if pooled_width <= 0:
            raise ValueError(f"Conformer input length too short: {n_samples}")
        return pooled_width * 40

    @staticmethod
    def _set_dropout(module: nn.Module, dropout: float) -> None:
        for child in module.modules():
            if isinstance(child, nn.Dropout):
                child.p = dropout

    def forward(self, x):
        _, logits = self.model(x)
        return logits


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


def build_model(model_name: str, cfg: Dict, dropout: float) -> Tuple[nn.Module, str]:
    n_channels = int(cfg["n_channels"])
    n_samples = int(cfg["n_samples"])
    n_classes = int(cfg["n_classes"])

    if model_name == "EEGNet":
        return (
            EEGNet(
                n_classes=n_classes,
                Chans=n_channels,
                Samples=n_samples,
                kernLenght=int(cfg.get("sampling_rate", 250) // 2),
                F1=4,
                D=4,
                F2=8,
                dropoutRate=dropout,
                norm_rate=0.5,
            ),
            "4d",
        )
    if model_name == "ShallowConvNet":
        return ShallowConvNetClassifier(n_classes=n_classes, input_ch=n_channels, input_time=n_samples), "4d"
    if model_name == "IFNet":
        return (
            IFNet(
                in_planes=n_channels,
                out_planes=64,
                kernel_size=63,
                radix=1,
                patch_size=32,
                time_points=n_samples,
                num_classes=n_classes,
            ),
            "3d",
        )
    if model_name == "EEGConformer":
        return ConformerClassifier(n_channels=n_channels, n_samples=n_samples, n_classes=n_classes, dropout=dropout), "4d"
    if model_name == "MSCFormer":
        return (
            MSCFormer(
                heads=8,
                depth=5,
                f1=16,
                pooling_size=52,
                dropout_rate=dropout,
                number_class=n_classes,
                number_channel=n_channels,
            ),
            "4d",
        )
    if model_name == "DBConformer":
        return (
            DBConformer(
                emb_size=40,
                tem_depth=5,
                chn_depth=5,
                chn=n_channels,
                n_classes=n_classes,
                n_samples=n_samples,
            ),
            "3d",
        )
    if model_name == "SlimSeiz":
        return SlimSeiz(input_channels=n_channels, num_classes=n_classes), "4d"
    raise ValueError(f"Unsupported supervised baseline: {model_name}")


def prepare_input(data: np.ndarray, input_mode: str) -> np.ndarray:
    if input_mode == "4d":
        return eeg_to_4d(data)
    if input_mode == "3d":
        return data.astype(np.float32, copy=False)
    raise ValueError(f"Unknown input mode: {input_mode}")


def make_loader(data: np.ndarray, labels: np.ndarray, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(data.astype(np.float32, copy=False)), torch.from_numpy(labels.astype(np.int64, copy=False)))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def compute_basic_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    acc = float((y_true == y_pred).mean() * 100.0) if len(y_true) else 0.0
    return {"Acc": acc}


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion, device: torch.device) -> Dict:
    model.eval()
    total_loss = 0.0
    y_true: List[np.ndarray] = []
    y_pred: List[np.ndarray] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True).float()
        y = y.to(device, non_blocking=True).long().view(-1)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * y.numel()
        y_true.append(y.detach().cpu().numpy())
        y_pred.append(logits.argmax(dim=1).detach().cpu().numpy())

    yt = np.concatenate(y_true, axis=0)
    yp = np.concatenate(y_pred, axis=0)
    metrics = compute_basic_metrics(yt, yp)
    metrics["loss"] = total_loss / max(len(loader.dataset), 1)
    metrics["correct"] = int((yt == yp).sum())
    metrics["total"] = int(len(yt))
    return metrics


def train_one_target(args, target_subject: int) -> Dict:
    cfg, source_subjects, (_, target_data, target_labels) = load_loso_subjects(args.dataset, target_subject)
    source_data, source_labels = concat_subjects(source_subjects)
    batch_size = args.batch_size or int(cfg["batch_size"])
    eval_batch_size = args.eval_batch_size or batch_size

    model, input_mode = build_model(args.model, cfg, args.dropout)
    train_data = prepare_input(source_data, input_mode)
    test_data = prepare_input(target_data, input_mode)
    train_loader = make_loader(train_data, source_labels, batch_size, shuffle=True, num_workers=args.num_workers)
    test_loader = make_loader(test_data, target_labels, eval_batch_size, shuffle=False, num_workers=args.num_workers)

    device = select_device(args.gpu_id)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    output_dir = Path(args.output_dir) / cfg["dataset"] / args.model / f"seed{args.seed}" / f"target{target_subject:02d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    best = {"acc": -1.0, "acc_epoch": 0, "loss": float("inf"), "loss_epoch": 0}
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True).float()
            y = y.to(device, non_blocking=True).long().view(-1)
            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * y.numel()
            train_correct += logits.argmax(dim=1).eq(y).sum().item()
            train_total += y.numel()

        metrics = evaluate(model, test_loader, criterion, device)
        row = {
            "epoch": epoch,
            "target_subject": target_subject,
            "acc": metrics["Acc"],
            "correct": metrics["correct"],
            "total": metrics["total"],
            "eval_loss": metrics["loss"],
            "train_loss": train_loss / max(train_total, 1),
            "train_acc": 100.0 * train_correct / max(train_total, 1),
        }
        rows.append(row)

        improved_acc = metrics["Acc"] > best["acc"]
        improved_loss = metrics["loss"] < best["loss"]
        if improved_acc:
            best["acc"] = metrics["Acc"]
            best["acc_epoch"] = epoch
        if improved_loss:
            best["loss"] = metrics["loss"]
            best["loss_epoch"] = epoch
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "dataset": cfg["dataset"],
                    "model": args.model,
                    "seed": args.seed,
                    "target_subject": target_subject,
                    "epoch": epoch,
                    "best": dict(best),
                    "config": cfg,
                    "args": vars(args),
                },
                output_dir / "best.pt",
            )
        else:
            patience_counter += 1

        if epoch == 1 or epoch % args.log_interval == 0 or improved_acc:
            print(
                f"[{args.model}][{cfg['dataset']}][seed={args.seed}][target={target_subject:02d}] "
                f"epoch={epoch:03d} acc={metrics['Acc']:.2f} best={best['acc']:.2f}@{best['acc_epoch']} "
                f"loss={row['train_loss']:.4f}",
                flush=True,
            )

        if args.smoke:
            break
        if patience_counter >= args.patience:
            print(
                f"[{args.model}][{cfg['dataset']}][seed={args.seed}][target={target_subject:02d}] "
                f"early_stop epoch={epoch} best={best['acc']:.2f}@{best['acc_epoch']}",
                flush=True,
            )
            break

    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": cfg["dataset"],
                "model": args.model,
                "seed": args.seed,
                "target_subject": target_subject,
                "best": best,
                "epochs_ran": len(rows),
                "batch_size": batch_size,
                "lr": args.lr,
                "dropout": args.dropout,
                "patience": args.patience,
            },
            f,
            indent=2,
        )
    return {"target_subject": target_subject, **best, "epochs_ran": len(rows)}


def parse_subjects(raw: Optional[str], dataset: str) -> List[int]:
    cfg = load_dataset_config(dataset)
    if raw is None or raw.strip().lower() == "all":
        return [int(s) for s in cfg["sub_list"]]
    return [int(x) for x in raw.replace(",", " ").split()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run supervised comparison baselines on PATCNet XW/TY LOSO data.")
    parser.add_argument("--model", required=True, choices=["EEGNet", "ShallowConvNet", "IFNet", "EEGConformer", "MSCFormer", "DBConformer", "SlimSeiz"])
    parser.add_argument("--dataset", default="XW", choices=["XW", "TY", "XW_30Chs_0p5_38hz", "TY_250hz_new_full_0p5_38hz"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--subjects", default=None, help="Target subject list, e.g. '1 2 3' or 'all'.")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--output-dir", default=str(PATCNET_ROOT / "experiments" / "supervised_baselines"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    setup_seed(args.seed)
    subjects = parse_subjects(args.subjects, args.dataset)
    if args.smoke:
        subjects = subjects[:1]
        args.epochs = min(args.epochs, 1)

    results = [train_one_target(args, int(subject)) for subject in subjects]
    mean_acc = float(np.mean([r["acc"] for r in results])) if results else float("nan")
    std_acc = float(np.std([r["acc"] for r in results])) if results else float("nan")
    print(
        f"[{args.model}] done dataset={load_dataset_config(args.dataset)['dataset']} "
        f"seed={args.seed} targets={len(results)} mean_acc={mean_acc:.2f} std_acc={std_acc:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
