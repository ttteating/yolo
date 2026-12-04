"""Fine-tune deer detectors, including YOLOv8n with backbone ES-MoE blocks."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import yaml
from common import (
    DATASETS,
    MODEL_LABELS,
    MODEL_WEIGHTS,
    MODEL_YAMLS,
    OFFICIAL_SHA256,
    REPO_ROOT,
    ROOT,
    dataset_provenance,
    load_dataset,
    load_local_ultralytics,
    package_root,
    sha256,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=DATASETS, required=True)
    parser.add_argument("--model", choices=MODEL_LABELS, default="master")
    parser.add_argument(
        "--splits-root", type=Path, help="Latest split output directory; alternatively DEER_SPLITS_ROOT"
    )
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--lr0", type=float, default=5e-5)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=Path, default=ROOT / "runs")
    parser.add_argument("--name")
    parser.add_argument(
        "--sparse-eval", action="store_true", help="Keep the checkpoint's native sparse evaluation path"
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate data, checkpoint and planned settings only")
    return parser.parse_args()


def set_dense_validation(trainer) -> None:
    """Match the official reproduction helper's corrected train/eval dispatch."""
    from ultralytics.nn.modules.moe.modules import ES_MOE

    targets = [getattr(trainer, "model", None)]
    ema = getattr(trainer, "ema", None)
    if ema is not None:
        targets.append(getattr(ema, "ema", None))
    changed = 0
    for model in targets:
        if model is None:
            continue
        for module in model.modules():
            if isinstance(module, ES_MOE):
                module.use_sparse_inference = False
                changed += 1
    if changed == 0:
        raise RuntimeError("No ES_MOE modules found; refusing to train a different architecture")


def main() -> None:
    args = parse_args()
    dataset_yaml, dataset = load_dataset(args.data, args.splits_root)
    default_weights = MODEL_WEIGHTS[args.model]
    weights = (args.weights or default_weights).expanduser().resolve()
    if not weights.is_file() or weights.stat().st_size == 0:
        raise FileNotFoundError(f"Pretrained checkpoint missing or empty: {weights}. Run scripts/download_weights.py")
    weight_hash = sha256(weights)
    if args.model == "master" and weight_hash != OFFICIAL_SHA256:
        raise ValueError(f"Expected the official EsMoE-N checkpoint hash {OFFICIAL_SHA256}, got {weight_hash}")
    if args.epochs < 1 or args.batch < 1 or args.imgsz < 32 or args.workers < 0 or args.lr0 <= 0:
        raise ValueError("epochs/batch/imgsz/lr0 must be positive and workers nonnegative")

    run_name = args.name or f"{args.model}_{args.data}_{datetime.now():%Y%m%d_%H%M%S}"
    train_args = {
        "data": str(dataset_yaml),
        "epochs": args.epochs,
        "patience": 20,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "cache": False,
        "device": args.device,
        "workers": args.workers,
        "seed": args.seed,
        "optimizer": "AdamW",
        "lr0": args.lr0,
        "lrf": 0.01,
        "momentum": 0.9,
        "weight_decay": 0.001,
        "warmup_epochs": 5.0,
        "cos_lr": True,
        "nbs": 64,
        "freeze": 0,
        "dropout": 0.0,
        "amp": True,
        "box": 7.5,
        "cls": 0.5,
        "dfl": 0.0,
        "moe_aux_gain": 1.5,
        "mosaic": 1.0,
        "mixup": 0.0,
        "copy_paste": 0.1,
        "project": str(args.project.resolve()),
        "name": run_name,
        "exist_ok": False,
        "pretrained": True,
        "save": True,
        "val": True,
        "plots": True,
    }

    print(
        yaml.safe_dump(
            {
                "framework_root": str(REPO_ROOT),
                "model_source": str(weights),
                "weights_sha256": weight_hash,
                "architecture": MODEL_LABELS[args.model],
                "model_choice": args.model,
                "dataset": str(dataset_yaml),
                "validation_dispatch": (
                    "native_sparse"
                    if args.model == "master" and args.sparse_eval
                    else "official_corrected_dense"
                    if args.model == "master"
                    else "dense_esmoe"
                    if args.model == "yolov8n_moe"
                    else "torchvision_native"
                    if args.model == "fasterrcnn"
                    else f"standard_{args.model}"
                ),
                "train": train_args,
            },
            sort_keys=False,
            allow_unicode=True,
        )
    )
    if args.model == "fasterrcnn":
        from fasterrcnn_adapter import build_model, describe, train

        print(yaml.safe_dump({"fasterrcnn_adapter": describe(train_args)}, sort_keys=False))
        if args.dry_run:
            detector = build_model(weights, args.imgsz, len(dataset["names"]) + 1)
            print(f"Pretrained architecture check passed: {type(detector).__name__}; SHA-256 {weight_hash}")
            return
        train(weights, dataset_yaml, dataset, train_args)
        return

    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runtime_config"))
    load_local_ultralytics()
    from ultralytics import YOLO
    from ultralytics.nn.modules.moe.modules import ES_MOE
    from ultralytics.utils import YAML

    model = YOLO(str(weights), task="detect")
    esmoe_count = sum(isinstance(module, ES_MOE) for module in model.model.modules())
    if args.model == "master" and esmoe_count != 4:
        raise RuntimeError(f"Expected official EsMoE-N with 4 ES_MOE blocks; found {esmoe_count}")
    if args.model not in {"master", "yolov8n_moe"} and esmoe_count:
        raise RuntimeError(f"Expected vanilla YOLOv8n without ES_MOE blocks; found {esmoe_count}")
    official_yaml = (
        Path(__file__).resolve().parents[1] / "configs" / "yolov8n-moe.yaml"
        if args.model == "yolov8n_moe"
        else package_root() / MODEL_YAMLS[args.model]
    )
    source_yaml = package_root() / MODEL_YAMLS["yolov8n"] if args.model == "yolov8n_moe" else official_yaml
    expected = YAML.load(source_yaml)
    for section in ("backbone", "head"):
        if model.model.yaml.get(section) != expected[section]:
            raise RuntimeError(f"Checkpoint {section} does not match the expected source YAML: {source_yaml}")
    pretrained_report = None
    trainer_class = None
    if args.model == "yolov8n_moe":
        from yolov8n_moe import YOLOv8nMoETrainer, build_model

        constructed, pretrained_report = build_model(model.model, len(dataset["names"]), args.seed, verbose=False)
        actual_moe_count = sum(isinstance(module, ES_MOE) for module in constructed.modules())
        if actual_moe_count != 4:
            raise RuntimeError(f"Expected four backbone ES_MOE blocks; found {actual_moe_count}")
        trainer_class = YOLOv8nMoETrainer
        print(yaml.safe_dump({"pretrained_mapping": pretrained_report}, sort_keys=False, allow_unicode=True))
    if args.dry_run:
        print(f"Pretrained architecture check passed: {official_yaml}; SHA-256 {weight_hash}")
        return
    if args.model in {"master", "yolov8n_moe"} and not args.sparse_eval:
        model.add_callback("on_pretrain_routine_end", set_dense_validation)
        model.add_callback("on_train_start", set_dense_validation)

    if trainer_class is None:
        model.train(**train_args)
    else:
        model.train(trainer=trainer_class, **train_args)
    save_dir = Path(model.trainer.save_dir)
    trained_esmoe_count = sum(isinstance(module, ES_MOE) for module in model.trainer.model.modules())
    manifest = {
        "architecture": MODEL_LABELS[args.model],
        "model_choice": args.model,
        "checkpoint": str(weights),
        "checkpoint_sha256": weight_hash,
        "dataset": str(dataset_yaml),
        "dataset_sha256": sha256(dataset_yaml),
        "train_args": train_args,
        "validation_dispatch": (
            "native_sparse"
            if args.model == "master" and args.sparse_eval
            else "official_corrected_dense"
            if args.model == "master"
            else "dense_esmoe"
            if args.model == "yolov8n_moe"
            else f"standard_{args.model}"
        ),
        "esmoe_blocks": trained_esmoe_count,
        "official_model_yaml": str(official_yaml),
        "pretrained_mapping": getattr(model.trainer, "pretrained_report", pretrained_report),
        **dataset_provenance(dataset_yaml),
    }
    (save_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Training complete: {save_dir}")


if __name__ == "__main__":
    main()
