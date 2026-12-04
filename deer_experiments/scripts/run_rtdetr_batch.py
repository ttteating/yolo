"""Run RT-DETR sequentially against explicitly selected completed YOLO baselines."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import statistics
import subprocess
import sys

from train import ROOT, project_path, read_yaml
from train_rtdetr import build_parser as single_parser, prepare


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-runs", nargs="+", required=True,
                        help="One completed baseline directory for each seed; specify exact directories")
    parser.add_argument("--weights", default="weights/rtdetr-l.pt")
    parser.add_argument("--device", default="0")
    parser.add_argument("--lr0", type=float, default=0.0001)
    parser.add_argument("--batch", type=int, help="Optional override, recorded as a comparison difference")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output", help="New batch directory; must not exist")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--check-model", action="store_true")
    modes.add_argument("--dry-run", action="store_true", help="Default: plan only; no model loading or output files")
    return parser


def make_jobs(args):
    jobs, signatures = [], set()
    controls = None
    for path in args.baseline_runs:
        argv = ["--baseline-run", path, "--weights", args.weights, "--device", args.device,
                "--lr0", str(args.lr0), "--amp" if args.amp else "--no-amp"]
        for key in ("batch", "workers"):
            if getattr(args, key) is not None:
                argv.extend([f"--{key}", str(getattr(args, key))])
        baseline, report, metadata, dataset, settings, differences = prepare(single_parser().parse_args(argv))
        signature = (report["data"], settings["seed"])
        if signature in signatures:
            raise ValueError(f"Duplicate scene/seed: {signature}")
        signatures.add(signature)
        # Group means are only meaningful for the same model and recipe.
        current = {"experiment": report["experiment"], "dataset_sha256": metadata["dataset_sha256"],
                   "architecture": metadata.get("pretrained_mapping", {}).get("architecture"),
                   "settings": {k: v for k, v in settings.items()
                                if k not in {"seed", "name", "project"}},
                   "baseline_args": {k: v for k, v in read_yaml(baseline / "args.yaml").items()
                                     if k not in {"seed", "name", "project", "save_dir", "model", "data"}}}
        if controls is not None and current != controls:
            raise ValueError("Baseline runs must use the same scene, architecture and training recipe")
        controls = current
        jobs.append({"baseline": str(baseline), "scene": report["data"], "seed": settings["seed"],
                     "training": settings, "differences_from_yolo": differences, "argv": argv})
    return jobs


def aggregate(batch):
    """Aggregate paired seeds, using metrics from each model's best validation epoch."""
    comparisons = sorted((batch / "training").glob("*/comparison.json"))
    if not comparisons:
        return
    metrics = ("precision", "recall", "map50", "map50-95")
    records = [json.loads(path.read_text(encoding="utf-8")) for path in comparisons]
    rows = []
    for group in ("yolo", "rtdetr", "rtdetr_minus_yolo"):
        for metric in metrics:
            values = [(r["rows"][0][metric] if group == "yolo" else
                       r["rows"][1][metric] if group == "rtdetr" else
                       r["metric_delta_rtdetr_minus_yolo"][metric]) for r in records]
            rows.append({"model": group, "metric": metric, "completed_pairs": len(values),
                         "mean": statistics.mean(values),
                         "sample_std": statistics.stdev(values) if len(values) > 1 else None})
    with (batch / "paired_statistics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (batch / "paired_statistics.json").write_text(json.dumps({
        "statistics": rows, "seeds": [r["rows"][1]["seed"] for r in records],
        "scope": "Completed paired seeds only; sample standard deviation, not significance testing. Validation metrics, not held-out test performance."
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    args = build_parser().parse_args()
    jobs = make_jobs(args)
    manifest = {"status": "planned", "jobs": jobs,
                "scope": "Whole pretrained detector comparison; native losses and preprocessing can differ"}
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    if not (args.run or args.check_model):
        print("Plan checked. Use --check-model or --run after placing weights/rtdetr-l.pt.")
        return
    weights = project_path(args.weights)
    if weights.name != "rtdetr-l.pt" or not weights.is_file():
        raise FileNotFoundError("Place official rtdetr-l.pt locally before starting the batch")
    batch = project_path(args.output or f"runs/rtdetr_batch/{datetime.now():%Y%m%d_%H%M%S_%f}")
    batch.mkdir(parents=True, exist_ok=False)
    manifest_path = batch / "plan.json"

    def save():
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    save()
    try:
        manifest["status"] = "checking_model"
        save()
        subprocess.run([sys.executable, "-u", str(ROOT / "scripts/train_rtdetr.py"),
                        *jobs[0]["argv"], "--check-model"], check=True, cwd=ROOT)
        if args.check_model:
            manifest["status"] = "checked"
            return
        manifest["status"] = "running"
        for index, job in enumerate(jobs, 1):
            manifest["current_job"] = index
            save()
            print(f"[{index}/{len(jobs)}] RT-DETR {job['scene']} seed={job['seed']}", flush=True)
            subprocess.run([sys.executable, "-u", str(ROOT / "scripts/train_rtdetr.py"),
                            *job["argv"], "--output", str(batch / "training")], check=True, cwd=ROOT)
            job["status"] = "complete"
            save()
        manifest["status"] = "complete"
    except (subprocess.CalledProcessError, KeyboardInterrupt):
        manifest["status"] = "interrupted"
        raise
    finally:
        save()
        aggregate(batch)
        if (batch / "training").is_dir():
            subprocess.run([sys.executable, str(ROOT / "scripts/summarize.py"),
                            "--project", str(batch / "training")], check=True, cwd=ROOT)
        print(f"Results: {batch}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
