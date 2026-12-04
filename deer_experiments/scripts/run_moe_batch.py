"""Run five MoE experiments sequentially, each with seeds 42, 1 and 88."""

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
JOBS = (
    ("moe", "night"),
    ("moe", "mixed"),
    ("moe_aux", "day"),
    ("moe_aux", "night"),
    ("moe_aux", "mixed"),
)
SEEDS = (42, 1, 88)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "weights", "device"):
        parser.add_argument(f"--{key}")
    for key in ("epochs", "batch", "imgsz", "workers", "patience"):
        parser.add_argument(f"--{key}", type=int)
    parser.add_argument("--dry-run", action="store_true", help="Check all jobs without training")
    args = parser.parse_args()
    common = []
    for key, value in vars(args).items():
        if key != "dry_run" and value is not None:
            common.extend([f"--{key}", str(value)])
    commands = [
        [sys.executable, "-u", str(ROOT / "scripts/train.py"), *common,
         "--experiment", experiment, "--data", data,
         "--seeds", *(str(seed) for seed in SEEDS)]
        for experiment, data in JOBS
    ]
    # Validate every dataset/configuration before starting the first training job.
    for (experiment, data), command in zip(JOBS, commands):
        print(f"\n[Check] {experiment} / {data} / seeds={SEEDS}", flush=True)
        subprocess.run([*command, "--dry-run"], check=True, cwd=ROOT)
    if args.dry_run:
        print("\nAll 15 configurations checked. No training started.", flush=True)
        return
    for index, ((experiment, data), command) in enumerate(zip(JOBS, commands), 1):
        print(f"\n[{index}/{len(JOBS)}] {experiment} / {data} / seeds={SEEDS}", flush=True)
        subprocess.run(command, check=True, cwd=ROOT)
    print("\nAll 15 training runs completed. Summary exported by train.py.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(f"\nBatch stopped (exit {exc.returncode}). Completed results are kept.", file=sys.stderr)
        raise SystemExit(exc.returncode)
