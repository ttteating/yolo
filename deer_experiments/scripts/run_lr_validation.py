"""Plan or run controlled AdamW learning-rate screening and Aux confirmation."""

import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import yaml

from train import DEFAULT_CONFIG, ROOT, project_path, read_yaml


def positive_lr(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("Learning rates must be finite and positive")
    return value


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("screen", "confirm"), default="screen")
    parser.add_argument("--data", choices=("day", "night", "mixed"), default="day")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--lrs", type=positive_lr, nargs="+", default=[5e-5, 5e-4, 1e-3])
    parser.add_argument("--baseline-lr", type=positive_lr)
    parser.add_argument("--moe-lr", type=positive_lr)
    parser.add_argument("--screen-seed", type=int, default=42)
    parser.add_argument("--confirm-seeds", type=int, nargs="+", default=[1, 42, 88])
    parser.add_argument("--epochs", type=int, default=100)
    for key in ("batch", "imgsz", "workers"):
        parser.add_argument(f"--{key}", type=int)
    parser.add_argument("--device")
    parser.add_argument("--weights")
    parser.add_argument("--output", help="New batch folder, relative to project root")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Actually train; default only checks configurations")
    mode.add_argument("--dry-run", action="store_true", help="Explicitly select the default check-only mode")
    return parser


def make_jobs(args, base):
    if args.epochs <= 0:
        raise ValueError("epochs must be positive")
    if args.stage == "screen":
        if args.baseline_lr is not None or args.moe_lr is not None:
            raise ValueError("Use --lrs for screening, selected learning rates for confirmation")
        seeds = [args.screen_seed]
        if len(set(args.lrs)) != len(args.lrs):
            raise ValueError("Duplicate screening learning rates")
        combinations = [(model, lr) for model in ("baseline", "moe") for lr in args.lrs]
    else:
        if args.baseline_lr is None or args.moe_lr is None:
            raise ValueError("Confirmation requires --baseline-lr and --moe-lr selected on validation data")
        seeds = args.confirm_seeds
        combinations = [("baseline", args.baseline_lr), ("moe", args.moe_lr), ("moe_aux", args.moe_lr)]
    if not seeds or any(seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be distinct nonnegative integers")
    jobs = []
    for model, lr in combinations:
        for seed in seeds:
            config = deepcopy(base)
            config.update(
                experiment=model, data=args.data, seed=seed, seeds=None,
                epochs=args.epochs, optimizer="AdamW", lr0=lr, lrf=0.01,
                momentum=0.937, weight_decay=0.0005, warmup_epochs=3.0,
                warmup_bias_lr=0.0, patience=0, cos_lr=False,
                deterministic=True, save=True, save_period=-1, val=True,
                aux_gain=1.0, moe_dynamic_schedule="none", moe_map_saturation_enabled=False,
            )
            for key in ("batch", "imgsz", "workers", "device", "weights"):
                value = getattr(args, key)
                if value is not None:
                    config[key] = value
            name = f"{model}_{args.data}_lr{lr!r}_seed{seed}"
            config["name"] = name
            jobs.append(config)
    return jobs


def main():
    args = build_parser().parse_args()
    base = read_yaml(project_path(args.config))
    jobs = make_jobs(args, base)
    if args.run:
        weights = project_path(args.weights or base["weights"])
        if not weights.is_file():
            raise FileNotFoundError(f"Pretrained checkpoint missing: {weights}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    batch_dir = project_path(args.output or f"runs/lr_validation/{args.data}_{args.stage}_{stamp}")
    # Never overwrite a previous plan or mix old/new architecture results.
    batch_dir.mkdir(parents=True, exist_ok=False)
    config_dir = batch_dir / "configs"
    config_dir.mkdir()
    project = batch_dir / "training"
    commands = []
    for job in jobs:
        job["project"] = str(project)
        path = config_dir / f"{job['name']}.yaml"
        path.write_text(yaml.safe_dump(job, allow_unicode=True, sort_keys=False), encoding="utf-8")
        commands.append([sys.executable, "-u", str(ROOT / "scripts/train.py"), "--config", str(path)])
    sources = [ROOT / "scripts/experiment_runtime.py", ROOT / "configs/models/yolov8n-moe.yaml"]
    fingerprints = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    manifest = {"stage": args.stage, "metric": "validation mAP50-95", "jobs": jobs,
                "source_sha256": fingerprints, "status": "planned"}
    manifest_path = batch_dir / "plan.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    for index, (job, command) in enumerate(zip(jobs, commands), 1):
        print(f"[{index}/{len(jobs)}] Check {job['name']}", flush=True)
        subprocess.run([*command, "--dry-run"], check=True, cwd=ROOT)
    print(f"Plan: {manifest_path}\nJobs: {len(jobs)}; epochs: {args.epochs}; warmup_bias_lr: 0", flush=True)
    if not args.run:
        print("Checks passed. No training started. Add --run to start a new batch.", flush=True)
        return
    manifest["status"] = "running"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        for index, (job, command) in enumerate(zip(jobs, commands), 1):
            print(f"[{index}/{len(jobs)}] Train {job['name']}", flush=True)
            subprocess.run(command, check=True, cwd=ROOT)
        subprocess.run([sys.executable, str(ROOT / "scripts/summarize.py"),
                        "--project", str(project)], check=True, cwd=ROOT)
    except (subprocess.CalledProcessError, KeyboardInterrupt):
        manifest["status"] = "interrupted"
        raise
    else:
        manifest["status"] = "complete"
    finally:
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"Batch stopped (exit {exc.returncode}); completed results are kept") from exc
