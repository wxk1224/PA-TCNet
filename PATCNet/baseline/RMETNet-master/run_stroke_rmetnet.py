from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from itertools import cycle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

THIS_DIR = Path(__file__).resolve().parent
BASELINE_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(BASELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(BASELINE_ROOT))

from gcn.baseshallow.SLANetMultiLayerRie import Net  # noqa: E402
from stroke_data import (  # noqa: E402
    concat_subjects,
    covariance_features,
    eeg_to_4d,
    load_dataset_config,
    load_loso_subjects,
)
from tools.MMDLoss import MMDLoss  # noqa: E402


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


def make_dataset(data: np.ndarray, labels: np.ndarray) -> TensorDataset:
    eeg = eeg_to_4d(data)
    cov = covariance_features(data)
    return TensorDataset(
        torch.from_numpy(eeg),
        torch.from_numpy(cov),
        torch.from_numpy(labels.astype(np.int64, copy=False)),
    )


def make_loader(dataset: TensorDataset, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def kappa_from_confusion(matrix: np.ndarray) -> float:
    n = np.sum(matrix)
    if n == 0:
        return 0.0
    po = np.trace(matrix) / n
    pe = np.sum(np.sum(matrix, axis=0) * np.sum(matrix, axis=1)) / (n * n)
    if pe == 1:
        return 0.0
    return float((po - pe) / (1 - pe))


@torch.no_grad()
def evaluate(model, loader, criterion, device: torch.device, n_classes: int) -> Dict:
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    for eeg, cov, labels in loader:
        eeg = eeg.to(device, non_blocking=True).float()
        cov = cov.to(device, non_blocking=True).float()
        labels = labels.to(device, non_blocking=True).long().view(-1)
        _, outputs = model(eeg, cov)
        loss = criterion(outputs, labels)
        preds = outputs.argmax(dim=1)
        total += labels.numel()
        correct += preds.eq(labels).sum().item()
        loss_sum += loss.item() * labels.numel()
        for y_true, y_pred in zip(labels.detach().cpu().numpy(), preds.detach().cpu().numpy()):
            confusion[int(y_true), int(y_pred)] += 1

    return {
        "loss": loss_sum / max(total, 1),
        "acc": 100.0 * correct / max(total, 1),
        "correct": correct,
        "total": total,
        "kappa": kappa_from_confusion(confusion),
        "confusion": confusion.tolist(),
    }


def train_one_target(args, target_subject: int) -> Dict:
    cfg, source_subjects, (_, target_data, target_labels) = load_loso_subjects(args.dataset, target_subject)
    if args.max_source_subjects is not None:
        source_subjects = source_subjects[: args.max_source_subjects]

    source_data, source_labels = concat_subjects(source_subjects)
    batch_size = args.batch_size or int(cfg["batch_size"])
    eval_batch_size = args.eval_batch_size or batch_size
    device = select_device(args.gpu_id)

    train_dataset = make_dataset(source_data, source_labels)
    target_dataset = make_dataset(target_data, target_labels)
    train_loader = make_loader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=args.num_workers)
    target_train_loader = make_loader(target_dataset, batch_size=batch_size, shuffle=True, num_workers=args.num_workers)
    target_eval_loader = make_loader(target_dataset, batch_size=eval_batch_size, shuffle=False, num_workers=args.num_workers)

    model = Net(
        num_classes=int(cfg["n_classes"]),
        num_channels=int(cfg["n_channels"]),
        sampling_rate=int(cfg["sampling_rate"]),
        input_samples=int(cfg["n_samples"]),
        dropout_rate=args.dropout,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    mmdloss = MMDLoss().to(device)
    optimizer = optim.Adam(
        params=list(model.parameters()),
        lr=args.lr,
        betas=(0.5, 0.999),
        weight_decay=args.weight_decay,
    )

    output_dir = Path(args.output_dir) / cfg["dataset"] / f"seed{args.seed}" / f"target{target_subject:02d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    best = {"acc": -1.0, "acc_epoch": 0, "loss": float("inf"), "loss_epoch": 0, "kappa": 0.0}
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_total_loss = 0.0
        running_cls_loss = 0.0
        running_mmd_loss = 0.0
        running_correct = 0
        running_count = 0
        num_batches = 0

        if len(train_loader) >= len(target_train_loader):
            paired_loader = zip(train_loader, cycle(target_train_loader))
            loop_len = len(train_loader)
        else:
            paired_loader = zip(cycle(train_loader), target_train_loader)
            loop_len = len(target_train_loader)

        for (source_eeg, source_cov, source_labels_batch), (target_eeg, target_cov, _) in paired_loader:
            source_eeg = source_eeg.to(device, non_blocking=True).float()
            source_cov = source_cov.to(device, non_blocking=True).float()
            source_labels_batch = source_labels_batch.to(device, non_blocking=True).long().view(-1)
            target_eeg = target_eeg.to(device, non_blocking=True).float()
            target_cov = target_cov.to(device, non_blocking=True).float()

            source_feature, outputs = model(source_eeg, source_cov)
            target_feature, _ = model(target_eeg, target_cov)
            cls_loss = criterion(outputs, source_labels_batch)
            domain_loss = mmdloss(source_feature, target_feature)
            total_loss = cls_loss + domain_loss

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()

            preds = outputs.argmax(dim=1)
            batch_count = source_labels_batch.numel()
            running_count += batch_count
            running_correct += preds.eq(source_labels_batch).sum().item()
            running_total_loss += total_loss.item()
            running_cls_loss += cls_loss.item()
            running_mmd_loss += domain_loss.item()
            num_batches += 1

            loop_len -= 1
            if loop_len <= 0:
                break

        metrics = evaluate(model, target_eval_loader, criterion, device, int(cfg["n_classes"]))
        row = {
            "epoch": epoch,
            "target_subject": target_subject,
            "acc": metrics["acc"],
            "correct": metrics["correct"],
            "total": metrics["total"],
            "kappa": metrics["kappa"],
            "eval_loss": metrics["loss"],
            "train_acc": 100.0 * running_correct / max(running_count, 1),
            "train_total_loss": running_total_loss / max(num_batches, 1),
            "train_cls_loss": running_cls_loss / max(num_batches, 1),
            "train_mmd_loss": running_mmd_loss / max(num_batches, 1),
        }
        rows.append(row)

        improved_loss = metrics["loss"] < best["loss"]
        improved_acc = metrics["acc"] > best["acc"]
        if improved_acc:
            best["acc"] = metrics["acc"]
            best["acc_epoch"] = epoch
            best["kappa"] = metrics["kappa"]
        if improved_loss:
            patience_counter = 0
            best["loss"] = metrics["loss"]
            best["loss_epoch"] = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "dataset": cfg["dataset"],
                    "seed": args.seed,
                    "target_subject": target_subject,
                    "epoch": epoch,
                    "best": {**best, "loss": metrics["loss"]},
                    "config": cfg,
                    "args": vars(args),
                },
                output_dir / "best.pt",
            )
        else:
            patience_counter += 1

        if epoch == 1 or epoch % args.log_interval == 0 or improved_acc:
            print(
                f"[RMETNet][{cfg['dataset']}][seed={args.seed}][target={target_subject:02d}] "
                f"epoch={epoch:03d} acc={metrics['acc']:.2f} best={best['acc']:.2f}@{best['acc_epoch']} "
                f"loss={row['train_total_loss']:.4f} mmd={row['train_mmd_loss']:.4f}",
                flush=True,
            )

        if args.smoke:
            break
        if patience_counter >= args.patience:
            print(
                f"[RMETNet][{cfg['dataset']}][seed={args.seed}][target={target_subject:02d}] "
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
    parser = argparse.ArgumentParser(description="Run original RMETNet on PATCNet XW/TY LOSO data.")
    parser.add_argument("--dataset", default="XW", choices=["XW", "TY", "XW_30Chs_0p5_38hz", "TY_250hz_new_full_0p5_38hz"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--subjects", default=None, help="Target subject list, e.g. '1 2 3' or 'all'.")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-source-subjects", type=int, default=None, help="Debug/smoke-test only; full runs leave unset.")
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--output-dir", default=str(BASELINE_ROOT.parent / "experiments" / "RMETNet"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    setup_seed(args.seed)
    subjects = parse_subjects(args.subjects, args.dataset)
    if args.smoke:
        subjects = subjects[:1]
        args.epochs = min(args.epochs, 1)

    results = []
    for target_subject in subjects:
        results.append(train_one_target(args, int(target_subject)))

    mean_acc = float(np.mean([r["acc"] for r in results])) if results else float("nan")
    std_acc = float(np.std([r["acc"] for r in results])) if results else float("nan")
    print(f"[RMETNet] done targets={len(results)} mean_acc={mean_acc:.2f} std_acc={std_acc:.2f}", flush=True)


if __name__ == "__main__":
    main()
