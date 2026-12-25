"""Reproduce the runs3 YOLOv8n baseline protocol for the RST ablations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
from uuid import uuid4

import torch
import yaml

from rst_yolov8n.train import REPO, sha256
from ultralytics.cfg import DEFAULT_CFG_DICT
from ultralytics.data.utils import img2label_paths

DEER = REPO / "yolo_master_deer"
BASELINES = DEER / "runs3" / "runs3_compare"
SPLITS = REPO / "deer_experiments" / "linshe_dataset" / "splits_v4" / "splits_txt"
SERVER_DATA_ROOT = PurePosixPath("/root/autodl-tmp/data")
CLASS_NAMES = {0: "Moschus berezovskii"}
RUNTIME_KEYS = {"save_dir", "effective_optimizer", "effective_optimizer_lrs"}


def read_baseline(split_seed, seed, weights_override):
    directory = BASELINES / f"compare_yolov8n_split{split_seed}_train{seed}"
    manifest_path, config_path = directory / "run_manifest.json", directory / "args.yaml"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if (
        manifest["model_choice"] != "yolov8n"
        or manifest["fold"] != f"seed_{split_seed}"
        or any(config.get(key) != value for key, value in manifest["train_args"].items())
        or config["seed"] != seed
        or config["model"] != manifest["checkpoint"]
        or config["data"] != manifest["dataset"]
        or config["pretrained"] is not True
        or config["resume"] is not False
    ):
        raise ValueError(f"Baseline manifest and effective args disagree in {directory}")
    recorded_checkpoint = PurePosixPath(manifest["checkpoint"])
    weights = (weights_override or DEER / "weights" / recorded_checkpoint.name).resolve()
    actual_hash = sha256(weights)
    if actual_hash != manifest["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint SHA-256 mismatch at {weights}: got {actual_hash}")
    return manifest_path, config_path, manifest, config, weights


def resolve_splits(source_dir, data_root, expected_hashes):
    """Verify original lists and resolve images in their original order."""
    lists, records = {}, {}
    for split in ("train", "val", "test"):
        source = source_dir / f"{split}_images.txt"
        source_hash = sha256(source)
        if source_hash != expected_hashes[split]:
            raise ValueError(f"{source} does not match the baseline {split} hash: {source_hash}")
        paths = []
        for line in source.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            relative = PurePosixPath(line.strip()).relative_to(SERVER_DATA_ROOT)
            if ".." in relative.parts:
                raise ValueError(f"Invalid dataset path in {source}: {line}")
            paths.append(str(data_root.joinpath(*relative.parts)))
        if not paths:
            raise ValueError(f"Empty split: {source}")
        for image, label in zip(paths, img2label_paths(paths)):
            if not Path(image).is_file() or not Path(label).is_file():
                raise FileNotFoundError(f"Missing image or label for {split}: {image}, {label}")
        lists[split] = [Path(path).as_posix() for path in paths]
        records[split] = {"original_list": str(source), "original_sha256": source_hash, "images": len(paths)}
    return lists, records


def write_dataset(run_dir, data_root, lists, records):
    dataset = {"path": data_root.as_posix(), "names": CLASS_NAMES}
    for split, images in lists.items():
        listing = run_dir / f"{split}.txt"
        with listing.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write("\n".join(images) + "\n")
        records[split].update(local_list=str(listing), local_sha256=sha256(listing))
        dataset[split] = listing.as_posix()
    data = run_dir / "data.yaml"
    data.write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")
    return data


def verify_gradients(parameters, label):
    gradients = [param.grad for param in parameters if param.requires_grad]
    if (
        not gradients
        or any(grad is None or not torch.isfinite(grad).all() for grad in gradients)
        or not any(torch.count_nonzero(grad) for grad in gradients)
    ):
        raise RuntimeError(f"Missing, nonfinite or zero gradients for {label}")


def smoke_model(trainer):
    """Exercise the actual trainer model and criterion on a synthetic deer batch."""
    trainer.setup_model()
    model = trainer.model.to(trainer.device).train()
    trainer.set_model_attributes()
    size = trainer.args.imgsz
    device = trainer.device
    batch = {
        "img": torch.rand(1, 3, size, size, device=device),
        "batch_idx": torch.zeros(2, device=device),
        "cls": torch.zeros(2, 1, device=device),
        "bboxes": torch.tensor([[0.3, 0.4, 0.015, 0.015], [0.7, 0.6, 0.25, 0.2]], device=device),
    }
    preds = model(batch["img"])
    expected = [(1, channels, size // stride, size // stride) for channels, stride in zip((64, 128, 256), (8, 16, 32))]
    shapes = [tuple(feature.shape) for feature in preds["feats"][:3]]
    if shapes != expected or tuple(preds["scores"].shape) != (1, 1, sum(h * w for _, _, h, w in expected)):
        raise RuntimeError(f"Unexpected detection features or class logits: {shapes}, {preds['scores'].shape}")
    loss, _ = model.loss(batch, preds)
    if not torch.isfinite(loss).all():
        raise RuntimeError(f"Nonfinite synthetic loss: {loss}")
    report = {"input_size": size, "detect_input_shapes": shapes, "loss": loss.detach().tolist()}

    if trainer.center_stride:
        logits = preds["center_logits"]
        center_size = size // trainer.center_stride
        if tuple(logits.shape) != (1, 1, center_size, center_size) or loss.numel() != 4 or loss[-1] <= 0:
            raise RuntimeError(f"Unexpected center shape or loss: {logits.shape}, {loss}")
        loss[-1].backward(retain_graph=True)
        verify_gradients(
            (param for name, param in model.named_parameters() if name.startswith(trainer.center_prefixes)),
            "OCDet BCFL branch",
        )
        verify_gradients(model.model[22].parameters(), "P3 RST from center loss alone")
        model.zero_grad(set_to_none=True)
        report.update(center_shape=list(logits.shape), center_loss_backward=True)
    loss.sum().backward()
    for index in (22, 23):
        verify_gradients(model.model[index].parameters(), f"RST layer {index}")
    report["total_loss_backward"] = True
    return report


def run_experiment(trainer_class, here, model_choice, p2_trainer=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-seed", type=int, required=True, choices=(42, 88, 123))
    parser.add_argument("--seed", type=int, required=True, choices=(88, 2026, 2027))
    parser.add_argument("--data-root", type=Path, required=True, help="Local copy of the original dataset image root")
    parser.add_argument("--weights", type=Path, help="Alternate local path to the same official checkpoint")
    parser.add_argument("--device", help="Override the baseline single GPU device, e.g. cpu")
    parser.add_argument("--project", type=Path, default=here / "runs" / "official_init")
    parser.add_argument("--dry-run", action="store_true", help="Build the trainer model and exercise forward/backward")
    if p2_trainer is not None:
        parser.add_argument("--center-stride", type=int, choices=(4, 8), default=8)
    args = parser.parse_args()
    if getattr(args, "center_stride", None) == 4:
        trainer_class = p2_trainer

    manifest_path, config_path, baseline, config, weights = read_baseline(args.split_seed, args.seed, args.weights)
    data_root = args.data_root.resolve()
    lists, split_records = resolve_splits(SPLITS / f"seed_{args.split_seed}", data_root, baseline["split_hashes"])
    overrides = {key: value for key, value in config.items() if key not in RUNTIME_KEYS}
    extra_defaults = DEFAULT_CFG_DICT.keys() - overrides.keys()
    if extra_defaults - {"use_iomin_suppress", "iomin_threshold", "iomin_area_ratio"}:
        raise ValueError(f"Unreviewed trainer defaults: {sorted(extra_defaults)}")
    overrides["use_iomin_suppress"] = False
    if args.device is not None:
        if "," in args.device:
            parser.error("This comparison uses a single training device")
        overrides["device"] = args.device

    project = args.project.resolve()
    project.mkdir(parents=True, exist_ok=True)
    prefix = f"{model_choice}_split{args.split_seed}_train{args.seed}"
    if trainer_class.center_stride:
        prefix += f"_s{trainer_class.center_stride}"
    if args.dry_run:
        prefix += "_dry"
    run_dir = project / f"{prefix}_{uuid4().hex[:12]}"
    run_dir.mkdir(exist_ok=False)
    data = write_dataset(run_dir, data_root, lists, split_records)
    model_cfg = trainer_class.model_cfg
    overrides.update(
        model=str(model_cfg), pretrained=str(weights), data=str(data), project=str(project), name=run_dir.name
    )
    trainer = trainer_class(cfg={**DEFAULT_CFG_DICT, "save_dir": str(run_dir)}, overrides=overrides)

    manifest = {
        "status": "initialized",
        "model_choice": model_choice,
        "model_yaml": str(model_cfg),
        "model_yaml_sha256": sha256(model_cfg),
        "weights": str(weights),
        "weights_sha256": baseline["checkpoint_sha256"],
        "split_seed": args.split_seed,
        "seed": args.seed,
        "data": str(data),
        "data_sha256": sha256(data),
        "splits": split_records,
        "baseline": {
            "manifest": str(manifest_path),
            "manifest_sha256": sha256(manifest_path),
            "args": str(config_path),
            "args_sha256": sha256(config_path),
            "original_checkpoint": baseline["checkpoint"],
            "original_dataset": baseline["dataset"],
        },
        "differences": {
            "model": "Variant graph and its new module initialization",
            "pretrained": "Explicit path to the checkpoint used by the baseline",
            "data": "Original split lists rebased to the local image root, preserving order",
            "project/name/save_dir": "New and exclusively reserved run directory",
            "use_iomin_suppress": "Disabled to match the earlier baseline without IoMin suppression",
            "iomin_threshold": "Inactive because IoMin suppression is disabled",
            "iomin_area_ratio": "Inactive because IoMin suppression is disabled",
        },
    }
    if trainer_class.center_stride:
        manifest["center_loss"] = trainer_class.center_loss

    def save_manifest(current, status):
        train_args = vars(current.args).copy()
        manifest["status"] = status
        manifest["train_args"] = train_args
        manifest["config_changes"] = {
            key: {"baseline": config.get(key), "run": train_args[key]}
            for key in train_args
            if key not in RUNTIME_KEYS and train_args[key] != config.get(key)
        }
        if train_args["device"] != config["device"]:
            manifest["differences"]["device"] = "Requested local device"
        if train_args["workers"] != config["workers"]:
            manifest["differences"]["workers"] = "Trainer adjusts dataloader workers on CPU/MPS"
        if hasattr(current, "pretrained_report"):
            manifest["pretrained_mapping"] = current.pretrained_report
        if status in {"training", "completed"}:
            manifest["amp_active"] = bool(current.amp)
        temporary = run_dir / "run_manifest.json.tmp"
        temporary.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
        temporary.replace(run_dir / "run_manifest.json")

    save_manifest(trainer, "initialized")
    try:
        if args.dry_run:
            manifest["dry_run"] = smoke_model(trainer)
            save_manifest(trainer, "dry_run_passed")
            print(json.dumps(manifest["dry_run"], indent=2))
        else:
            trainer.add_callback("on_pretrain_routine_end", lambda current: save_manifest(current, "training"))
            trainer.train()
            save_manifest(trainer, "completed")
    except Exception as exc:
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        save_manifest(trainer, "failed")
        raise
    print(f"Run manifest: {run_dir / 'run_manifest.json'}")
