"""Run paired YOLO-Master and YOLOv8n fine-tuning across deer domains."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

from common import DATASETS, MODEL_LABELS, ROOT

SCENARIOS = tuple(DATASETS)
MODELS = tuple(MODEL_LABELS)
DEFAULT_SEEDS = (42, 123, 88)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=("all", *SCENARIOS), default="all")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--lr0", type=float, default=5e-5)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    parser.add_argument("--splits-root", type=Path)
    parser.add_argument("--project", type=Path, default=ROOT / "runs")
    parser.add_argument("--run", action="store_true", help="Train serially after every plan passes dry-run")
    parser.add_argument(
        "--plan-only", action="store_true", help="Write the command matrix without asserting data/weight readiness"
    )
    parser.add_argument("--plan-output", type=Path, default=ROOT / "docs/comparison_cv_plan.json")
    args = parser.parse_args()
    if args.plan_only and args.run:
        parser.error("--plan-only cannot be combined with --run")
    if not math.isfinite(args.lr0) or args.lr0 <= 0:
        raise ValueError("lr0 must be finite and positive")
    if any(seed < 0 for seed in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("seeds must be unique nonnegative integers")

    scenarios = SCENARIOS if args.data == "all" else (args.data,)
    train_script = ROOT / "scripts" / "train.py"
    jobs = []
    for scenario in scenarios:
        for seed in args.seeds:
            for model in args.models:
                name = f"compare_{model}_{scenario}_seed{seed}"
                command = [
                    sys.executable,
                    str(train_script),
                    "--data",
                    scenario,
                    "--model",
                    model,
                    "--epochs",
                    str(args.epochs),
                    "--batch",
                    str(args.batch),
                    "--imgsz",
                    str(args.imgsz),
                    "--lr0",
                    str(args.lr0),
                    "--device",
                    args.device,
                    "--workers",
                    str(args.workers),
                    "--seed",
                    str(seed),
                    "--name",
                    name,
                ]
                command += ["--project", str(args.project)]
                if args.splits_root:
                    command += ["--splits-root", str(args.splits_root)]
                jobs.append((scenario, seed, model, command))

    args.plan_output.parent.mkdir(parents=True, exist_ok=True)
    args.plan_output.write_text(
        json.dumps(
            [{"fold": fold, "seed": seed, "model": model, "command": command} for fold, seed, model, command in jobs],
            indent=2,
        ),
        encoding="utf-8",
    )
    if args.plan_only:
        print(f"Wrote {len(jobs)} planned jobs to {args.plan_output}; weights/data have not been checked.")
        return

    for index, (scenario, seed, model, command) in enumerate(jobs, 1):
        print(f"[dry-run {index}/{len(jobs)}] {scenario} / seed={seed} / {model}", flush=True)
        subprocess.run([*command, "--dry-run"], check=True, cwd=ROOT.parent)

    if not args.run:
        print("Plans passed. Add --run to start training.", flush=True)
        return

    for index, (scenario, seed, model, command) in enumerate(jobs, 1):
        print(f"[train {index}/{len(jobs)}] {scenario} / seed={seed} / {model}", flush=True)
        subprocess.run(command, check=True, cwd=ROOT.parent)


if __name__ == "__main__":
    main()
