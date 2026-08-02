from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from patcnet import build_patcnet_from_config, load_patcnet_checkpoint
from patcnet.data import DEFAULT_TY_ROOT, DEFAULT_XW_ROOT, load_subject


METRIC_KEYS = ("Acc", "Kappa", "F1-Score", "Precision", "Recall", "AUC")
CKPT_PATTERN = re.compile(
    r"sub(?P<subject>\d+)_fold(?P<fold>\d+)_epoch(?P<epoch>\d+)_acc(?P<acc>\d+(?:\.\d+)?)_loss(?P<loss>\d+(?:\.\d+)?)\.pth"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Strict PATCNet checkpoint retest.")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="PATCNet directory.")
    parser.add_argument("--dataset", choices=("all", "XW_30Chs", "TY_250hz_new_full"), default="all")
    parser.add_argument("--device", default="cuda", help="cuda, cuda:0, or cpu.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--xw-root", type=Path, default=DEFAULT_XW_ROOT)
    parser.add_argument("--ty-root", type=Path, default=DEFAULT_TY_ROOT)
    parser.add_argument("--tolerance", type=float, default=1e-12)
    parser.add_argument("--indent", type=int, default=2)
    return parser.parse_args()


def resolve_device(device_name: str) -> torch.device:
    if device_name.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device_name)
    return torch.device("cpu")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_reference_metrics(path: Path) -> dict[int, dict[str, float]]:
    rows = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            subject_id = int(row["subject_id"])
            rows[subject_id] = {key: float(row[key]) for key in METRIC_KEYS}
    return rows


def find_checkpoint(ckpt_dir: Path, subject_id: int, fold_idx: int) -> Path:
    candidates = []
    for path in ckpt_dir.glob(f"sub{subject_id}_fold{fold_idx}_*.pth"):
        match = CKPT_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        candidates.append(
            (
                float(match.group("acc")),
                -float(match.group("loss")),
                int(match.group("epoch")),
                path,
            )
        )
    if not candidates:
        raise FileNotFoundError(f"No checkpoint for subject={subject_id}, fold={fold_idx} in {ckpt_dir}")
    candidates.sort(reverse=True)
    return candidates[0][3]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, n_classes: int) -> dict[str, float]:
    average = "binary" if n_classes == 2 else "macro"
    result = {
        "Acc": float(accuracy_score(y_true, y_pred)),
        "Kappa": float(cohen_kappa_score(y_true, y_pred)),
        "F1-Score": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
        "Precision": float(precision_score(y_true, y_pred, average=average, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, average=average, zero_division=0)),
    }
    if n_classes == 2:
        result["AUC"] = float(roc_auc_score(y_true, y_prob[:, 1]))
    else:
        result["AUC"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    return result


def evaluate_subject(
    config: dict,
    checkpoint_path: Path,
    subject_id: int,
    *,
    device: torch.device,
    batch_size: int,
    xw_root: Path,
    ty_root: Path,
) -> dict:
    model = build_patcnet_from_config(config).to(device)
    load_result = load_patcnet_checkpoint(model, checkpoint_path, map_location="cpu", source_namespace="auto", strict=True)
    model.eval()

    x_np, y_np = load_subject(config["dataset"], subject_id, xw_root=xw_root, ty_root=ty_root)
    x_np = x_np.astype(np.float32)
    y_np = y_np.astype(np.int64)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_np), torch.from_numpy(y_np)),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )
    y_true_rows = []
    y_pred_rows = []
    y_prob_rows = []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            logits = model(x_batch.to(device))
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            y_true_rows.append(y_batch.numpy())
            y_pred_rows.append(preds.cpu().numpy())
            y_prob_rows.append(probs.cpu().numpy())

    y_true = np.concatenate(y_true_rows)
    y_pred = np.concatenate(y_pred_rows)
    y_prob = np.concatenate(y_prob_rows)
    return {
        "checkpoint": checkpoint_path.name,
        "load_missing": list(load_result.missing_keys),
        "load_unexpected": list(load_result.unexpected_keys),
        "metrics": compute_metrics(y_true, y_pred, y_prob, int(config.get("n_classes", 2))),
        "wrong_count": int(np.sum(y_pred != y_true)),
        "n_trials": int(y_true.shape[0]),
    }


def retest_dataset(root: Path, dataset_key: str, device: torch.device, args: argparse.Namespace) -> dict:
    config_path = root / "configs" / f"{dataset_key}_best_config.json"
    reference_path = root / "reference_results" / dataset_key / "subject_metrics.csv"
    ckpt_dir = root / "checkpoints" / dataset_key

    config = load_json(config_path)
    reference = read_reference_metrics(reference_path)
    subject_ids = list(config["sub_list"])
    batch_size = args.batch_size or int(config.get("eval_batch_size", config.get("batch_size", 64)))

    subject_rows = {}
    load_issue_count = 0
    diffs = []
    for fold_idx, subject_id in enumerate(subject_ids, start=1):
        checkpoint_path = find_checkpoint(ckpt_dir, subject_id, fold_idx)
        subject_result = evaluate_subject(
            config,
            checkpoint_path,
            subject_id,
            device=device,
            batch_size=batch_size,
            xw_root=args.xw_root,
            ty_root=args.ty_root,
        )
        subject_rows[subject_id] = subject_result
        if subject_result["load_missing"] or subject_result["load_unexpected"]:
            load_issue_count += 1
        for key in METRIC_KEYS:
            expected = reference[subject_id][key]
            actual = subject_result["metrics"][key]
            delta = actual - expected
            if abs(delta) > args.tolerance:
                diffs.append(
                    {
                        "subject_id": subject_id,
                        "metric": key,
                        "expected": expected,
                        "actual": actual,
                        "delta": delta,
                    }
                )

    summary = {
        key: {
            "mean": float(np.mean([subject_rows[sid]["metrics"][key] for sid in subject_ids])),
            "std": float(np.std([subject_rows[sid]["metrics"][key] for sid in subject_ids])),
        }
        for key in METRIC_KEYS
    }
    expected_summary = {
        key: {
            "mean": float(np.mean([reference[sid][key] for sid in subject_ids])),
            "std": float(np.std([reference[sid][key] for sid in subject_ids])),
        }
        for key in METRIC_KEYS
    }
    return {
        "dataset": dataset_key,
        "variant": config.get("variant"),
        "device": str(device),
        "subjects": len(subject_ids),
        "strict_load_ok": load_issue_count == 0,
        "load_issue_count": load_issue_count,
        "diff_count": len(diffs),
        "first_diffs": diffs[:20],
        "summary": summary,
        "expected_summary": expected_summary,
        "wrong_counts": {str(sid): subject_rows[sid]["wrong_count"] for sid in subject_ids},
    }


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    device = resolve_device(args.device)
    datasets = ["XW_30Chs", "TY_250hz_new_full"] if args.dataset == "all" else [args.dataset]
    result = {
        "root": str(root),
        "device": str(device),
        "datasets": [retest_dataset(root, dataset_key, device, args) for dataset_key in datasets],
    }
    print(json.dumps(result, ensure_ascii=False, indent=args.indent))


if __name__ == "__main__":
    main()
