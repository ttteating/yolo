"""Train pretrained YOLOv8 using the local YOLO-Master checkout."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime

import yaml


ROOT = Path(__file__).resolve().parents[1]
FRAMEWORK = ROOT / "YOLO-Master"
DEFAULT_CONFIG = ROOT / "configs/train/experiment.yaml"
DATASETS = {key: ROOT / f"configs/datasets/deer_{key}.yaml" for key in ("day", "night", "mixed")}
CONTROL_KEYS = {"experiment", "data", "weights", "project", "name", "aux_gain", "seeds"}
FORBIDDEN_KEYS = {"model", "pretrained", "resume", "cfg", "task", "mode", "exist_ok", "time"}


def project_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def read_yaml(path):
    with path.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return data


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Config path, relative to project root")
    parser.add_argument("--data", choices=DATASETS)
    parser.add_argument("--weights")
    parser.add_argument("--experiment", choices=["baseline", "moe", "moe_aux"])
    for key in ("epochs", "batch", "imgsz", "workers", "patience"):
        parser.add_argument(f"--{key}", type=int)
    seed_options = parser.add_mutually_exclusive_group()
    seed_options.add_argument("--seed", type=int, help="Run one seed, overriding the configured seeds list")
    seed_options.add_argument("--seeds", type=int, nargs="+", help="Run seeds sequentially in separate processes")
    parser.add_argument("--device")
    parser.add_argument("--name")
    parser.add_argument("--dry-run", action="store_true", help="Inspect configuration without loading a model or training")
    parser.add_argument("--check-model", action="store_true", help="Load pretrained weights and verify model mapping without training")
    return parser


def prepare(args):
    config_file = project_path(args.config)
    config = read_yaml(config_file)
    for key, value in vars(args).items():
        if key not in {"config", "dry_run", "check_model", "seeds"} and value is not None:
            config[key] = value
    unexpected = FORBIDDEN_KEYS.intersection(config)
    if unexpected:
        raise ValueError(f"Controlled by this entry point; remove these keys: {sorted(unexpected)}")
    if config.get("experiment") not in {"baseline", "moe", "moe_aux"}:
        raise ValueError("experiment must be baseline, moe, or moe_aux")
    gain = config.get("aux_gain", 1.0)
    if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not 0 < gain < float("inf"):
        raise ValueError("aux_gain must be finite and positive (used only for moe_aux)")
    controlled = {"moe_aux_gain", "mot_aux_gain", "moa_aux_gain", "latent_aux_gain", "mixture_aux_budget"}
    if controlled.intersection(config):
        raise ValueError("Set aux_gain instead; routed auxiliary switches are controlled by experiment")
    if str(config.get("device", "0")) not in {"cpu", "mps"} and not str(config.get("device", "0")).isdigit():
        raise ValueError("This entry point currently supports one device: a GPU index, cpu, or mps")
    if config.get("data") not in DATASETS:
        raise ValueError("data must be day, night, or mixed")
    for key in ("epochs", "batch", "imgsz"):
        value = config.get(key)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("workers", "seed", "patience"):
        value = config.get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if config.get("save") is not True or config.get("save_period") != -1 or config.get("val") is not True:
        raise ValueError("Keep save: true, save_period: -1, val: true for best/last validation checkpoints")
    if not isinstance(config.get("weights"), str) or not config["weights"]:
        raise ValueError("weights must specify a local pretrained .pt file")
    weights = project_path(config["weights"])
    if weights.suffix.lower() != ".pt":
        raise ValueError("weights must be a .pt checkpoint")
    dataset_file = DATASETS[config["data"]].resolve()
    dataset = read_yaml(dataset_file)
    if "path" in dataset:
        raise ValueError("Dataset YAML must omit path; train/val are relative to its directory")
    for split in ("train", "val"):
        entries = dataset[split] if isinstance(dataset[split], list) else [dataset[split]]
        for entry in entries:
            directory = (dataset_file.parent / entry).resolve()
            if not directory.is_dir():
                raise FileNotFoundError(f"Missing {split} image directory: {directory}")
    if dataset.get("names") != {0: "deer"}:
        raise ValueError("Expected one class: 0: deer")
    name = config.get("name")
    if name is None:
        name = f"{config['experiment']}_{config['data']}_seed{config['seed']}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    if not isinstance(name, str) or not name or name in {".", ".."} or any(c in name for c in '/\\:'):
        raise ValueError("name must be a single directory name")
    output = project_path(config.get("project", "runs"))
    train_args = {key: value for key, value in config.items() if key not in CONTROL_KEYS}
    train_args.update(data=str(dataset_file), project=str(output), name=name, pretrained=True, exist_ok=False)
    train_args.update(moe_aux_gain=gain if config["experiment"] == "moe_aux" else 0.0,
                      mot_aux_gain=0.0, moa_aux_gain=0.0, latent_aux_gain=0.0)
    if config.get("moe_dynamic_schedule", "none") != "none" or config.get("moe_map_saturation_enabled", False):
        raise ValueError("Keep automatic MoE loss schedules disabled for controlled comparisons")
    return config_file, config, weights, dataset_file, train_args


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def selected_seeds(args):
    if args.seed is not None:
        seeds = [args.seed]
    else:
        config = read_yaml(project_path(args.config))
        seeds = args.seeds if args.seeds is not None else config.get("seeds")
        if seeds is None:
            seeds = [config.get("seed")]
    if not isinstance(seeds, list) or not seeds or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("seeds must be a nonempty list of nonnegative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must not contain duplicates")
    return seeds


def run_seed_batch(args, seeds):
    commands = []
    for seed in seeds:
        child_args = argparse.Namespace(**vars(args))
        child_args.seed, child_args.seeds = seed, None
        config_file, config, _, _, train_args = prepare(child_args)
        if config.get("name") is not None:
            child_args.name = f"{config['name']}_seed{seed}"
        command = [sys.executable, str(Path(__file__).resolve())]
        for key, value in vars(child_args).items():
            if value is None:
                continue
            flag = "--" + key.replace("_", "-")
            if isinstance(value, bool):
                if value:
                    command.append(flag)
            else:
                command.extend([flag, str(value)])
        commands.append(command)
    # Validate every configuration before starting any expensive training.
    for index, (seed, command) in enumerate(zip(seeds, commands), 1):
        print(f"\n[{index}/{len(seeds)}] Running seed={seed}", flush=True)
        subprocess.run(command, check=True, cwd=ROOT)
    if not args.dry_run and not args.check_model:
        subprocess.run([sys.executable, str(ROOT / "scripts/summarize.py"),
                        "--project", train_args["project"]], check=True, cwd=ROOT)


def main():
    args = build_parser().parse_args()
    seeds = selected_seeds(args)
    if len(seeds) > 1:
        run_seed_batch(args, seeds)
        return
    args.seed = seeds[0]
    config_file, config, weights, dataset_file, train_args = prepare(args)
    print(yaml.safe_dump({
        "experiment": config["experiment"], "pretrained_weights": str(weights),
        "model_profile": "yolov8n" if config["experiment"] == "baseline" else "yolov8n-backbone-p2-p3-p4-p5-esmoe",
        "weights_exist": weights.is_file(), "best_metric": "validation mAP50-95", "train": train_args,
    }, sort_keys=False, allow_unicode=True), flush=True)
    if args.dry_run:
        print("Configuration and dataset directories checked. No model loaded; no training started.")
        if not weights.is_file():
            print(f"Before training, place pretrained weights at: {weights}")
        return
    if not weights.is_file():
        raise FileNotFoundError(f"Pretrained weights not found: {weights}. Place the file or edit weights in {config_file}")
    if not (FRAMEWORK / "ultralytics/__init__.py").is_file():
        raise FileNotFoundError(f"Local YOLO-Master checkout not found: {FRAMEWORK}")

    # Import this checkout, even if another ultralytics package is installed.
    sys.path.insert(0, str(FRAMEWORK))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT, get_cfg
    from experiment_runtime import BASE_CONFIG, MOE_CONFIG, TRAINERS, build_model, validate_source

    unknown = set(train_args) - set(DEFAULT_CFG_DICT)
    if unknown:
        raise ValueError(f"Unknown training parameters: {sorted(unknown)}")
    effective_args = vars(get_cfg(overrides=train_args))
    weight_hash = sha256(weights)
    model = YOLO(str(weights), task="detect")
    if model.task != "detect":
        raise ValueError("Expected an object detection checkpoint")
    validate_source(model.model)
    if args.check_model:
        checked_model, report = build_model(model.model, config["experiment"], 1, config["seed"],
                                            deterministic=config["deterministic"])
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"Model mapping verified: {sum(p.numel() for p in checked_model.parameters())} parameters. No training started.")
        return

    def record_run(trainer):
        if int(os.environ.get("RANK", "-1")) not in (-1, 0):
            return
        destination = Path(trainer.save_dir)
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(config_file, destination / "experiment_source.yaml")
        shutil.copyfile(dataset_file, destination / "dataset_source.yaml")
        model_config = BASE_CONFIG if config["experiment"] == "baseline" else MOE_CONFIG
        shutil.copyfile(model_config, destination / "model_source.yaml")
        record = {
            "experiment": config["experiment"], "data_choice": config["data"],
            "weights": str(weights), "weights_sha256": weight_hash,
            "dataset_yaml": str(dataset_file), "dataset_sha256": sha256(dataset_file),
            "model_yaml": str(model_config), "model_sha256": sha256(model_config),
            "best_metric": "validation mAP50-95", "requested": config,
            "effective_parameters": effective_args,
            "trainer_parameters": vars(trainer.args),
            "pretrained_mapping": trainer.pretrained_report,
            "note": "dataset_source.yaml is a source snapshot; its relative paths refer to configs/datasets/",
        }
        (destination / "experiment.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        (destination / "pretrained_mapping.json").write_text(
            json.dumps(trainer.pretrained_report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        from ultralytics.utils.torch_utils import init_seeds
        init_seeds(config["seed"], deterministic=config["deterministic"])

    def clean_recovery_snapshot(trainer):
        # The framework uses this temporary file for recovery during training.
        if int(os.environ.get("RANK", "-1")) in (-1, 0):
            recovery = Path(trainer.save_dir) / "weights/last_healthy.pt"
            if recovery.is_file():
                recovery.unlink()

    model.add_callback("on_train_start", record_run)
    model.add_callback("on_train_end", clean_recovery_snapshot)
    from experiment_results import BestEpochRecorder
    best_recorder = BestEpochRecorder()
    model.add_callback("on_train_start", best_recorder.start)
    model.add_callback("on_model_save", best_recorder)
    model.add_callback("on_fit_epoch_end", best_recorder.end_epoch)
    model.train(trainer=TRAINERS[config["experiment"]], **train_args)
    best_recorder.save(model.trainer, config)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"Run failed (exit {exc.returncode}); remaining seeds were not started. Completed results are kept.") from exc
