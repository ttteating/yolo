"""Compare complete pretrained YOLO12n and author ES-MoE-N on the deer dataset."""

import argparse
from copy import deepcopy
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

from train import ROOT, FRAMEWORK, DATASETS, DEFAULT_CONFIG, project_path, read_yaml, sha256

EXPERIMENTS = ("paper_baseline", "paper_master")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data", choices=DATASETS, default="day")
    parser.add_argument("--models", choices=("baseline", "master", "both"), default="both",
                        help="Train/check only YOLO12 baseline, only Master, or both")
    parser.add_argument("--baseline-weights", default="weights/yolo12n.pt")
    parser.add_argument("--master-weights", default="weights/YOLO-Master-EsMoE-N.pt")
    parser.add_argument("--epochs", type=int, default=100)
    seed_options = parser.add_mutually_exclusive_group()
    seed_options.add_argument("--seed", type=int, default=42, help="Run one seed (default: 42)")
    seed_options.add_argument("--seeds", type=int, nargs="+",
                              help="Run both models for each seed sequentially, e.g. 88 188")
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--aux-gain", type=float, default=1.0)
    for key in ("batch", "imgsz", "workers"):
        parser.add_argument(f"--{key}", type=int)
    parser.add_argument("--device")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False,
                        help="Enable mixed precision explicitly; default is full precision")
    parser.add_argument("--output")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--check-model", action="store_true", help="Check both real checkpoints, without training")
    modes.add_argument("--dry-run", action="store_true", help="Default: inspect plan/dataset, no model loading")
    parser.add_argument("--job", help=argparse.SUPPRESS)
    return parser


def make_jobs(args, base):
    seeds = args.seeds if args.seeds is not None else [args.seed]
    if args.epochs <= 0 or any(seed < 0 for seed in seeds):
        raise ValueError("epochs must be positive; seed must be nonnegative")
    if len(seeds) != len(set(seeds)):
        raise ValueError("seeds must be unique")
    if any(not math.isfinite(v) or v <= 0 for v in (args.lr0, args.aux_gain)):
        raise ValueError("lr0 and aux-gain must be finite and positive")
    jobs = []
    for seed in seeds:
        for experiment, weights in zip(EXPERIMENTS, (args.baseline_weights, args.master_weights)):
            if args.models == "baseline" and experiment != "paper_baseline":
                continue
            if args.models == "master" and experiment != "paper_master":
                continue
            config = deepcopy(base)
            config.update(experiment=experiment, data=args.data, weights=weights, seeds=None,
                          epochs=args.epochs, seed=seed, optimizer="AdamW", lr0=args.lr0,
                          lrf=0.01, momentum=0.937, weight_decay=0.0005, warmup_epochs=3.0,
                          warmup_bias_lr=0.0, patience=0, cos_lr=False, amp=args.amp,
                          deterministic=True, save=True, save_period=-1, val=True,
                          aux_gain=args.aux_gain, moe_dynamic_schedule="none", moe_map_saturation_enabled=False)
            for key in ("batch", "imgsz", "workers", "device"):
                value = getattr(args, key)
                if value is not None:
                    config[key] = value
            config["name"] = f"{experiment}_{args.data}_seed{seed}"
            prepare(config)
            jobs.append(config)
    return jobs


def prepare(config):
    from train import CONTROL_KEYS, FORBIDDEN_KEYS
    if config.get("experiment") not in EXPERIMENTS:
        raise ValueError("Unknown paper comparison experiment")
    if FORBIDDEN_KEYS.intersection(config):
        raise ValueError("Remove model/pretrained/resume/cfg and other controlled options from config")
    routed = {"moe_aux_gain", "mot_aux_gain", "moa_aux_gain", "latent_aux_gain", "mixture_aux_budget"}
    if routed.intersection(config):
        raise ValueError("Use --aux-gain; auxiliary options are controlled by this entry point")
    for key in ("epochs", "batch", "imgsz"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("workers", "seed"):
        if type(config.get(key)) is not int or config[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    device = str(config.get("device", "0"))
    if device not in {"cpu", "mps"} and not device.isdigit():
        raise ValueError("Use a single GPU index, cpu, or mps")
    if config["data"] not in DATASETS:
        raise ValueError("Unknown deer dataset")
    dataset_path = DATASETS[config["data"]]
    dataset = read_yaml(dataset_path)
    if "path" in dataset or dataset.get("names") != {0: "deer"}:
        raise ValueError("Keep the existing single-class deer dataset YAML with relative paths")
    for split in ("train", "val"):
        entries = dataset[split] if isinstance(dataset[split], list) else [dataset[split]]
        for entry in entries:
            if not (dataset_path.parent / entry).resolve().is_dir():
                raise FileNotFoundError(f"Missing {split} images: {entry}")
    weights = project_path(config["weights"])
    if weights.suffix.lower() != ".pt":
        raise ValueError("Provide local .pt pretrained checkpoints")
    settings = {key: value for key, value in config.items() if key not in CONTROL_KEYS}
    settings.update(data=str(dataset_path), project=str(project_path(config.get("project", "runs/paper_validation"))),
                    name=config["name"], exist_ok=False, pretrained=True,
                    moe_aux_gain=config["aux_gain"] if config["experiment"] == "paper_master" else 0.0,
                    mot_aux_gain=0.0, moa_aux_gain=0.0, latent_aux_gain=0.0)
    return weights, dataset_path, settings


def run_job(config_path, check_only=False):
    config = read_yaml(config_path)
    weights, dataset, settings = prepare(config)
    if not weights.is_file():
        raise FileNotFoundError(f"Missing pretrained checkpoint: {weights}")
    sys.path.insert(0, str(FRAMEWORK))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "Ultralytics"))
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT, get_cfg
    from paper_runtime import CONFIGS, TRAINERS, build_model, dense_validation
    from experiment_results import BestEpochRecorder

    unknown = set(settings) - set(DEFAULT_CFG_DICT)
    if unknown:
        raise ValueError(f"Unknown training parameters: {sorted(unknown)}")
    get_cfg(overrides=settings)
    model = YOLO(str(weights), task="detect")
    if check_only:
        checked, report = build_model(model.model, config["experiment"], config["seed"])
        import torch
        checked.eval()
        with torch.no_grad():
            prediction = checked(torch.zeros(1, 3, 64, 64))[0]
        if not torch.isfinite(prediction).all():
            raise ValueError("Checkpoint forward check produced NaN/Inf")
        report["finite_forward_check"] = "passed; CPU synthetic 64x64 input, not a dataset accuracy evaluation"
        report["parameters"] = sum(p.numel() for p in checked.parameters())
        report["weights_sha256"] = sha256(weights)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return
    recorder = BestEpochRecorder()
    model_config = CONFIGS[config["experiment"]]
    weight_hash = sha256(weights)

    def record_run(trainer):
        destination = Path(trainer.save_dir)
        record = {
            "experiment": config["experiment"], "data_choice": config["data"], "requested": config,
            "weights": str(weights), "weights_sha256": weight_hash,
            "dataset_sha256": sha256(dataset), "model_sha256": sha256(model_config),
            "trainer_parameters": vars(trainer.args), "pretrained_mapping": trainer.pretrained_report,
            "source_sha256": {name: sha256(ROOT / "scripts" / name) for name in
                              ("paper_runtime.py", "run_paper_validation.py", "experiment_results.py")},
            "scope": "complete pretrained models on deer validation split; training histories may differ",
        }
        for source, filename in ((config_path, "experiment_source.yaml"),
                                 (dataset, "dataset_source.yaml"), (model_config, "model_source.yaml")):
            shutil.copyfile(source, destination / filename)
        (destination / "experiment.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        (destination / "pretrained_mapping.json").write_text(
            json.dumps(trainer.pretrained_report, ensure_ascii=False, indent=2), encoding="utf-8")
        from ultralytics.utils.torch_utils import init_seeds
        init_seeds(config["seed"], deterministic=config["deterministic"])

    model.add_callback("on_pretrain_routine_end", dense_validation)
    model.add_callback("on_train_epoch_start", dense_validation)
    model.add_callback("on_train_start", record_run)
    model.add_callback("on_train_start", recorder.start)
    model.add_callback("on_model_save", recorder)
    model.add_callback("on_fit_epoch_end", recorder.end_epoch)
    def clean_recovery_snapshot(trainer):
        recovery = Path(trainer.save_dir) / "weights/last_healthy.pt"
        if recovery.is_file():
            recovery.unlink()

    model.add_callback("on_train_end", clean_recovery_snapshot)
    model.train(trainer=TRAINERS[config["experiment"]], **settings)
    recorder.save(model.trainer, config)


def main():
    args = build_parser().parse_args()
    if args.job:
        run_job(project_path(args.job), check_only=args.check_model)
        return
    jobs = make_jobs(args, read_yaml(project_path(args.config)))
    # Fail before creating a batch or training either model if either checkpoint is absent.
    if args.run or args.check_model:
        for job in jobs:
            weights = project_path(job["weights"])
            if not weights.is_file():
                raise FileNotFoundError(f"Missing pretrained checkpoint: {weights}")
    batch_dir = project_path(args.output or f"runs/paper_validation/{args.data}_{datetime.now():%Y%m%d_%H%M%S_%f}")
    batch_dir.mkdir(parents=True, exist_ok=False)
    (batch_dir / "configs").mkdir()
    commands = []
    for job in jobs:
        job["project"] = str(batch_dir / "training")
        path = batch_dir / "configs" / f"{job['name']}.yaml"
        path.write_text(yaml.safe_dump(job, allow_unicode=True, sort_keys=False), encoding="utf-8")
        commands.append([sys.executable, "-u", str(Path(__file__).resolve()), "--job", str(path)])
    manifest = {"status": "planned", "jobs": jobs, "mode": "complete pretrained transfer",
                "metric": "validation mAP50-95", "amp": jobs[0]["amp"],
                "note": "No exact paper reproduction or isolated MoE effect claim; dense validation workaround enabled"}
    manifest_path = batch_dir / "plan.json"

    def save_plan():
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    save_plan()
    print(yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False), flush=True)
    print(f"Plan: {manifest_path}", flush=True)
    if not (args.run or args.check_model):
        print("Dataset/config checks passed. No weights loaded or training started. Use --check-model or --run.")
        return
    try:
        manifest["status"] = "checking_models"
        save_plan()
        for command in commands:
            subprocess.run([*command, "--check-model"], check=True, cwd=ROOT)
        if args.check_model:
            manifest["status"] = "checked"
            return
        manifest["status"] = "running"
        save_plan()
        for index, command in enumerate(commands, 1):
            print(f"[{index}/{len(jobs)}] Train {jobs[index - 1]['name']}", flush=True)
            subprocess.run(command, check=True, cwd=ROOT)
        manifest["status"] = "complete"
    except (subprocess.CalledProcessError, KeyboardInterrupt):
        manifest["status"] = "interrupted"
        raise
    finally:
        save_plan()
        if (batch_dir / "training").is_dir():
            subprocess.run([sys.executable, str(ROOT / "scripts/summarize.py"),
                            "--project", str(batch_dir / "training")], check=True, cwd=ROOT)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"Stopped (exit {exc.returncode}); completed results are kept") from exc
