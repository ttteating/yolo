"""Screen MoE learning rates with three seeds and early stopping; isolated from paper runs."""

import argparse
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

import yaml

from train import ROOT, DEFAULT_CONFIG, build_parser as train_parser, prepare, read_yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("moe", "moe_aux"), default="moe")
    parser.add_argument("--aux-gains", type=float, nargs="+", default=[1.0],
                        help="Auxiliary loss gains to screen for moe_aux; default: 1.0")
    parser.add_argument("--data", choices=("day", "night", "mixed"), default="day")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 88, 66])
    parser.add_argument("--lrs", type=float, nargs="+", default=[0.00005, 0.0001, 0.0005])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", help="New batch directory, must not exist")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--dry-run", action="store_true", help="Default: check plans without training or writing files")
    args = parser.parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or any(s < 0 for s in args.seeds):
        raise ValueError("Seeds must be unique nonnegative integers")
    if len(set(args.lrs)) != len(args.lrs) or any(not 0 < lr < float("inf") for lr in args.lrs):
        raise ValueError("Learning rates must be unique, finite and positive")
    if len(set(args.aux_gains)) != len(args.aux_gains) or any(not 0 < g < float("inf") for g in args.aux_gains):
        raise ValueError("Auxiliary gains must be unique, finite and positive")
    if args.experiment == "moe" and args.aux_gains != [1.0]:
        raise ValueError("--aux-gains only applies to --experiment moe_aux")
    batch = Path(args.output) if args.output else ROOT / f"runs/{args.experiment}_tuning/{args.data}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    if not batch.is_absolute():
        batch = ROOT / batch
    base = read_yaml(DEFAULT_CONFIG)
    jobs = []
    for lr, gain in ((lr, gain) for lr in args.lrs for gain in args.aux_gains):
        for seed in args.seeds:
            config = deepcopy(base)
            suffix = f"_aux{gain:g}" if args.experiment == "moe_aux" else ""
            config.update(experiment=args.experiment, aux_gain=gain, data=args.data, weights="weights/yolov8n.pt",
                          seed=seed, seeds=None, epochs=args.epochs, patience=args.patience,
                          optimizer="AdamW", lr0=lr, momentum=0.937, lrf=0.01,
                          weight_decay=0.0005, warmup_epochs=3.0, warmup_bias_lr=0.0,
                          mosaic=1.0, close_mosaic=0, device=args.device,
                          name=f"{args.experiment}_{args.data}_lr{lr:g}{suffix}_seed{seed}", project=str(batch / "training"))
            jobs.append(config)
    # Validate all plans through the real training entry point, using temporary config files.
    import tempfile
    with tempfile.TemporaryDirectory() as temporary:
        for index, config in enumerate(jobs):
            path = Path(temporary) / f"job{index}.yaml"
            path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            prepare(train_parser().parse_args(["--config", str(path), "--seed", str(config["seed"])]))
    print(json.dumps({"jobs": len(jobs), "experiment": args.experiment,
                      "aux_gains": args.aux_gains if args.experiment == "moe_aux" else [0.0],
                      "data": args.data, "seeds": args.seeds, "learning_rates": args.lrs,
                      "max_epochs": args.epochs, "patience": args.patience,
                      "close_mosaic": 0, "output": str(batch)}, indent=2), flush=True)
    if not args.run:
        print("Plan checked. Add --run to train.")
        return
    weights = ROOT / "weights/yolov8n.pt"
    if not weights.is_file() or weights.stat().st_size == 0:
        raise FileNotFoundError("Missing or empty weights/yolov8n.pt; download the official checkpoint first")
    batch.mkdir(parents=True, exist_ok=False)
    (batch / "configs").mkdir()
    manifest = {"status": "running", "jobs": jobs, "completed": [],
                "note": "Same 60-epoch maximum budget by default; patience=20; choose settings on validation only"}

    def save():
        (batch / "plan.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save()
    try:
        for index, config in enumerate(jobs, 1):
            path = batch / "configs" / f"{config['name']}.yaml"
            path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            print(f"[{index}/{len(jobs)}] {config['name']}", flush=True)
            subprocess.run([sys.executable, "-u", str(ROOT / "scripts/train.py"),
                            "--config", str(path), "--seed", str(config["seed"])], check=True, cwd=ROOT)
            manifest["completed"].append(config["name"])
            save()
        manifest["status"] = "complete"
    except (subprocess.CalledProcessError, KeyboardInterrupt):
        manifest["status"] = "interrupted"
        raise
    finally:
        save()
        if (batch / "training").is_dir():
            subprocess.run([sys.executable, str(ROOT / "scripts/summarize_all.py"),
                            "--project", str(batch / "training"), "--output", str(batch / "summary")],
                           check=True, cwd=ROOT)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
