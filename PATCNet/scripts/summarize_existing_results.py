#!/usr/bin/env python
"""Summarize currently available PATCNet comparison results.

This script is intentionally read-only. It combines queue status, stdout final
markers, result.txt files, and per-target summary.json files into one compact
CSV/Markdown snapshot.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path
from typing import Any


SCRIPT_ROOT = Path(__file__).resolve().parent
PATCNET_ROOT = SCRIPT_ROOT.parent
REPO_ROOT = PATCNET_ROOT.parent
EXPERIMENTS_ROOT = PATCNET_ROOT / "experiments"
LAUNCH_ROOT = EXPERIMENTS_ROOT / "launch_logs"


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def job_arg(job: dict[str, Any], name: str) -> str | None:
    args = list(job.get("ResolvedArgs") or job.get("Args") or [])
    for idx, value in enumerate(args):
        if value == name and idx + 1 < len(args):
            return str(args[idx + 1])
    return None


def expected_targets(dataset: str) -> int | None:
    config_path = PATCNET_ROOT / "configs" / f"{dataset}_config.json"
    if not config_path.exists():
        return None
    config = read_json(config_path)
    if isinstance(config.get("sub_list"), list):
        return len(config["sub_list"])
    return config.get("n_subjects")


def parse_acc_std_pair(cell: str) -> tuple[float | None, float | None]:
    # save_results writes "0.6070卤0.0698" because of a legacy encoding typo.
    numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", cell)
    if not numbers:
        return None, None
    mean = float(numbers[0]) * 100.0
    std = float(numbers[1]) * 100.0 if len(numbers) > 1 else None
    return mean, std


def parse_result_file(path: Path) -> dict[str, Any] | None:
    if not path.exists() or not path.is_file():
        return None
    average_line = None
    for line in read_text(path).splitlines():
        if line.strip().startswith("Average"):
            average_line = line
    if not average_line:
        return None
    cells = [cell.strip() for cell in average_line.split("|")]
    if len(cells) < 2:
        return None
    mean, std = parse_acc_std_pair(cells[1])
    if mean is None:
        return None
    return {
        "targets_done": None,
        "mean_acc_percent": mean,
        "std_acc_percent": std,
        "source": str(path),
    }


def final_from_stdout(job: dict[str, Any]) -> dict[str, Any] | None:
    stdout_path = Path(str(job.get("Stdout") or ""))
    if not stdout_path.exists():
        return None
    text = read_text(stdout_path)

    done_matches = list(
        re.finditer(
            r"\[(?P<model>[^\]]+)\]\s+done(?:\s+dataset=(?P<dataset>\S+))?"
            r".*?targets=(?P<targets>\d+)\s+mean_acc=(?P<mean>[-+]?\d+(?:\.\d+)?)"
            r"\s+std_acc=(?P<std>[-+]?\d+(?:\.\d+)?)",
            text,
        )
    )
    if done_matches:
        match = done_matches[-1]
        return {
            "targets_done": int(match.group("targets")),
            "mean_acc_percent": float(match.group("mean")),
            "std_acc_percent": float(match.group("std")),
            "source": str(stdout_path),
        }

    report_matches = list(re.finditer(r"\[Finished\]\s+Final report saved to:\s*(.+)", text))
    if report_matches:
        report_path = Path(report_matches[-1].group(1).strip())
        parsed = parse_result_file(report_path)
        if parsed:
            return parsed
    return None


def summary_root(job: dict[str, Any]) -> Path | None:
    model = str(job.get("Model"))
    dataset = str(job.get("Dataset"))
    seed = int(job.get("Seed"))
    if model in {"EEGNet", "ShallowConvNet", "IFNet", "EEGConformer", "MSCFormer", "DBConformer", "SlimSeiz"}:
        return EXPERIMENTS_ROOT / "supervised_baselines" / dataset / model / f"seed{seed}"
    if model == "MSD-DDA":
        return EXPERIMENTS_ROOT / "MSD-DDA" / dataset / f"seed{seed}"
    if model == "RMETNet":
        return EXPERIMENTS_ROOT / "RMETNet" / dataset / f"seed{seed}"
    if model == "SSAS":
        return EXPERIMENTS_ROOT / "SSAS" / dataset / f"seed{seed}"
    return None


def partial_from_summary_json(job: dict[str, Any]) -> dict[str, Any] | None:
    root = summary_root(job)
    if root is None or not root.exists():
        return None
    rows = []
    for path in sorted(root.glob("target*/summary.json")):
        try:
            data = read_json(path)
            acc = float(data["best"]["acc"])
            if acc <= 1.0:
                acc *= 100.0
            rows.append((int(data.get("target_subject", len(rows) + 1)), acc))
        except Exception:
            continue
    if not rows:
        return None
    accs = [acc for _, acc in rows]
    return {
        "targets_done": len(rows),
        "mean_acc_percent": statistics.fmean(accs),
        "std_acc_percent": statistics.pstdev(accs) if len(accs) > 1 else 0.0,
        "source": str(root),
    }


def exp_name(job: dict[str, Any]) -> str | None:
    return job_arg(job, "--exp-name")


def final_or_partial_from_result_dir(job: dict[str, Any], include_partial: bool = False) -> dict[str, Any] | None:
    model = str(job.get("Model"))
    dataset = str(job.get("Dataset"))
    name = exp_name(job)
    if not name:
        return None

    if model == "SSTDA":
        root = EXPERIMENTS_ROOT / "SSTDA" / dataset / "SSTDA"
        candidates = sorted(root.glob(f"*{name}*/results/*result.txt")) if root.exists() else []
        if candidates:
            parsed = parse_result_file(candidates[-1])
            if parsed:
                parsed["targets_done"] = expected_targets(dataset)
                return parsed
    elif model == "UA-DANN":
        root = EXPERIMENTS_ROOT / "UA_DANN" / dataset / "UA-DAAN"
        candidates = sorted(root.glob(f"*{name}*/results/*result.txt")) if root.exists() else []
        if candidates:
            parsed = parse_result_file(candidates[-1])
            if parsed:
                parsed["targets_done"] = expected_targets(dataset)
                return parsed

        if not include_partial:
            return None

        exp_dirs = sorted(root.glob(f"*{name}*")) if root.exists() else []
        if exp_dirs:
            latest = exp_dirs[-1]
            best_by_subject: dict[int, float] = {}
            for ckpt in (latest / "ckpt").glob("sub*_epoch*_acc*_loss*.pth"):
                match = re.search(r"sub(?P<sub>\d+)_epoch\d+_acc(?P<acc>\d+(?:\.\d+)?)_", ckpt.name)
                if not match:
                    continue
                sub = int(match.group("sub"))
                acc = float(match.group("acc")) * 100.0
                best_by_subject[sub] = max(best_by_subject.get(sub, 0.0), acc)
            if best_by_subject:
                accs = list(best_by_subject.values())
                return {
                    "targets_done": len(best_by_subject),
                    "mean_acc_percent": statistics.fmean(accs),
                    "std_acc_percent": statistics.pstdev(accs) if len(accs) > 1 else 0.0,
                    "source": str(latest / "ckpt"),
                }
    return None


def summarize_job(job: dict[str, Any]) -> dict[str, Any]:
    expected = expected_targets(str(job.get("Dataset")))
    queue_status = str(job.get("Status"))
    final = final_from_stdout(job)
    # For running jobs, same exp-name result files can be stale artifacts from a
    # prior retry. Only current stdout final markers are authoritative while the
    # process is still running.
    if final is None and queue_status != "running":
        final = final_or_partial_from_result_dir(job, include_partial=False)
    stdout_path = Path(str(job.get("Stdout") or ""))
    has_started = bool(job.get("StartedAt")) or stdout_path.exists()
    partial = None
    if not final and has_started and queue_status == "running" and str(job.get("Model")) == "UA-DANN":
        partial = None
    elif not final and has_started:
        partial = partial_from_summary_json(job) or final_or_partial_from_result_dir(job, include_partial=True)

    effective_status = str(job.get("Status"))
    result = final or partial
    if final:
        effective_status = "completed_by_result"
    elif partial and effective_status not in {"running", "pending"}:
        effective_status = "partial"

    targets_done = result.get("targets_done") if result else 0
    if targets_done is None and final:
        targets_done = expected

    return {
        "id": job.get("Id"),
        "model": job.get("Model"),
        "dataset": job.get("Dataset"),
        "seed": job.get("Seed"),
        "queue_status": job.get("Status"),
        "effective_status": effective_status,
        "targets_done": targets_done,
        "targets_expected": expected,
        "mean_acc_percent": round(result["mean_acc_percent"], 4) if result else "",
        "std_acc_percent": round(result["std_acc_percent"], 4) if result and result.get("std_acc_percent") is not None else "",
        "source": result.get("source") if result else "",
    }


def write_markdown(rows: list[dict[str, Any]], path: Path) -> None:
    headers = [
        "model",
        "dataset",
        "seed",
        "queue_status",
        "effective_status",
        "targets_done",
        "targets_expected",
        "mean_acc_percent",
        "std_acc_percent",
    ]
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(h, "")) for h in headers) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="20260801_052601")
    parser.add_argument("--output-dir", default="")
    args = parser.parse_args()

    log_root = LAUNCH_ROOT / f"all_comparison_seed0_4_{args.run_id}"
    status_path = log_root / "status.json"
    if not status_path.exists():
        raise FileNotFoundError(status_path)

    jobs = read_json(status_path)
    if isinstance(jobs, dict):
        jobs = [jobs]

    rows = [summarize_job(job) for job in jobs]
    rows.sort(key=lambda r: (str(r["dataset"]), int(r["seed"]), str(r["model"])))

    output_dir = Path(args.output_dir) if args.output_dir else log_root
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "existing_results_summary.csv"
    md_path = output_dir / "existing_results_summary.md"

    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    write_markdown(rows, md_path)

    completed = sum(1 for row in rows if row["effective_status"] == "completed_by_result")
    running = sum(1 for row in rows if row["queue_status"] == "running")
    pending = sum(1 for row in rows if row["queue_status"] == "pending")
    print(f"summary_csv={csv_path}")
    print(f"summary_md={md_path}")
    print(f"jobs={len(rows)} completed_by_result={completed} running={running} pending={pending}")
    for row in rows:
        if row["effective_status"] == "completed_by_result":
            print(
                f"{row['model']} {row['dataset']} seed{row['seed']}: "
                f"{row['mean_acc_percent']}±{row['std_acc_percent']} "
                f"targets={row['targets_done']}/{row['targets_expected']}"
            )


if __name__ == "__main__":
    main()
