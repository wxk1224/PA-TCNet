from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

THIS_DIR = Path(__file__).resolve().parent
BASELINE_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(BASELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(BASELINE_ROOT))

import models  # noqa: E402
import utils  # noqa: E402
from stroke_data import flatten_eeg, load_dataset_config, load_loso_subjects  # noqa: E402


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


def make_loader(data, labels, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    dataset = utils.CustomDataset(data, labels)
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def update_domain_weights(avg_cls_losses: Sequence[float]) -> List[float]:
    top_k = min(3, len(avg_cls_losses))
    sorted_indices = sorted(range(len(avg_cls_losses)), key=lambda k: avg_cls_losses[k])
    weights = [0.0] * len(avg_cls_losses)
    for idx in sorted_indices[:top_k]:
        weights[idx] = 1.0 / top_k
    return weights


@torch.no_grad()
def evaluate(model, target_loader, domain_weights: Sequence[float], device: torch.device, number_of_source: int) -> Dict:
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    for data, target in target_loader:
        data = data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True).view(-1)
        preds = model(data, number_of_source)
        preds_softmax = [F.softmax(pred, dim=1) for pred in preds]
        fused_pred = sum(w * pred for w, pred in zip(domain_weights, preds_softmax))
        loss_sum += F.nll_loss(torch.log(fused_pred + 1e-8), target, reduction="sum").item()
        pred_label = fused_pred.argmax(dim=1)
        correct += pred_label.eq(target).sum().item()
        total += target.numel()
    return {
        "loss": loss_sum / max(total, 1),
        "acc": 100.0 * correct / max(total, 1),
        "correct": correct,
        "total": total,
    }


def train_one_target(args, target_subject: int) -> Dict:
    cfg, source_subjects, (_, target_data, target_labels) = load_loso_subjects(args.dataset, target_subject)
    if args.max_source_domains is not None:
        source_subjects = source_subjects[: args.max_source_domains]
    batch_size = args.batch_size or int(cfg["batch_size"])
    input_dim = int(cfg["n_channels"]) * int(cfg["n_samples"])
    device = select_device(args.gpu_id)

    source_loaders = [
        make_loader(flatten_eeg(data), labels, batch_size, shuffle=True, num_workers=args.num_workers)
        for _, data, labels in source_subjects
    ]
    target_train_loader = make_loader(
        flatten_eeg(target_data),
        target_labels,
        batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    target_eval_loader = make_loader(
        flatten_eeg(target_data),
        target_labels,
        args.eval_batch_size or batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = models.MSMDAERNet(
        pretrained=False,
        number_of_source=len(source_loaders),
        number_of_category=int(cfg["n_classes"]),
        input_dim=input_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    domain_weights = [1.0 / len(source_loaders) for _ in source_loaders]
    best = {"acc": -1.0, "epoch": 0, "loss": None}
    patience_counter = 0
    source_iters = [iter(loader) for loader in source_loaders]
    target_iter = iter(target_train_loader)
    rows = []

    output_dir = Path(args.output_dir) / cfg["dataset"] / f"seed{args.seed}" / f"target{target_subject:02d}"
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_cls_losses = [[] for _ in source_loaders]
        epoch_mmd_losses = [[] for _ in source_loaders]
        epoch_lsd_losses = [[] for _ in source_loaders]
        epoch_total_losses = []

        for domain_idx, source_loader in enumerate(source_loaders):
            try:
                source_data, source_label = next(source_iters[domain_idx])
            except StopIteration:
                source_iters[domain_idx] = iter(source_loader)
                source_data, source_label = next(source_iters[domain_idx])

            try:
                target_batch, _ = next(target_iter)
            except StopIteration:
                target_iter = iter(target_train_loader)
                target_batch, _ = next(target_iter)

            source_data = source_data.to(device, non_blocking=True)
            source_label = source_label.to(device, non_blocking=True).view(-1)
            target_batch = target_batch.to(device, non_blocking=True)

            cls_loss, mmd_loss, lsd_loss, transfer_loss = model(
                source_data,
                number_of_source=len(source_loaders),
                data_tgt=target_batch,
                label_src=source_label,
                mark=domain_idx,
            )

            loss_weight = 1.0 / (1.0 + torch.exp(torch.tensor(100.0 - epoch, device=device)))
            gamma = loss_weight / 50.0
            total_loss = (
                domain_weights[domain_idx] * cls_loss
                + 0.3 * ((1.0 - loss_weight) * mmd_loss + loss_weight * lsd_loss)
                + gamma * transfer_loss
            )

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()

            epoch_cls_losses[domain_idx].append(float(cls_loss.detach().cpu()))
            epoch_mmd_losses[domain_idx].append(float(mmd_loss.detach().cpu()))
            epoch_lsd_losses[domain_idx].append(float(lsd_loss.detach().cpu()))
            epoch_total_losses.append(float(total_loss.detach().cpu()))

        avg_cls_losses = [float(np.mean(losses)) if losses else math.inf for losses in epoch_cls_losses]
        avg_mmd_losses = [float(np.mean(losses)) if losses else math.inf for losses in epoch_mmd_losses]
        avg_lsd_losses = [float(np.mean(losses)) if losses else math.inf for losses in epoch_lsd_losses]
        domain_weights = update_domain_weights(avg_cls_losses)
        metrics = evaluate(model, target_eval_loader, domain_weights, device, len(source_loaders))

        row = {
            "epoch": epoch,
            "target_subject": target_subject,
            "acc": metrics["acc"],
            "correct": metrics["correct"],
            "total": metrics["total"],
            "eval_loss": metrics["loss"],
            "train_total_loss": float(np.mean(epoch_total_losses)),
            "train_cls_loss": float(np.mean(avg_cls_losses)),
            "train_mmd_loss": float(np.mean(avg_mmd_losses)),
            "train_lsd_loss": float(np.mean(avg_lsd_losses)),
            "domain_weights": json.dumps(domain_weights),
        }
        rows.append(row)

        improved = metrics["acc"] > best["acc"]
        if improved:
            best = {"acc": metrics["acc"], "epoch": epoch, "loss": metrics["loss"]}
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "dataset": cfg["dataset"],
                    "seed": args.seed,
                    "target_subject": target_subject,
                    "epoch": epoch,
                    "best": best,
                    "domain_weights": domain_weights,
                    "config": cfg,
                    "args": vars(args),
                },
                output_dir / "best.pt",
            )
        else:
            patience_counter += 1

        if epoch == 1 or epoch % args.log_interval == 0 or improved:
            print(
                f"[MSD-DDA][{cfg['dataset']}][seed={args.seed}][target={target_subject:02d}] "
                f"epoch={epoch:03d} acc={metrics['acc']:.2f} best={best['acc']:.2f}@{best['epoch']} "
                f"loss={row['train_total_loss']:.4f}",
                flush=True,
            )

        if args.smoke:
            break
        if patience_counter >= args.patience:
            print(
                f"[MSD-DDA][{cfg['dataset']}][seed={args.seed}][target={target_subject:02d}] "
                f"early_stop epoch={epoch} best={best['acc']:.2f}@{best['epoch']}",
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
    parser = argparse.ArgumentParser(description="Run original MSD-DDA on PATCNet XW/TY LOSO data.")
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
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-source-domains", type=int, default=None, help="Debug/smoke-test only; full runs leave unset.")
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--output-dir", default=str(BASELINE_ROOT.parent / "experiments" / "MSD-DDA"))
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
    print(f"[MSD-DDA] done targets={len(results)} mean_acc={mean_acc:.2f} std_acc={std_acc:.2f}", flush=True)


if __name__ == "__main__":
    main()
