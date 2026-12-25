"""Train YOLOv8n with a GT-masked HBS branch used only during training."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ULTRALYTICS = next(path for path in REPO.iterdir() if path.name.lower() == "ultralytics")
sys.path.insert(0, str(REPO))


def install_local_ultralytics() -> None:
    """Import this repository's Ultralytics package before trainer modules."""
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO / "yolo_master_deer"))
    if "ultralytics" in sys.modules:
        imported = Path(sys.modules["ultralytics"].__file__).resolve()
        if ULTRALYTICS not in imported.parents:
            raise RuntimeError(f"A different ultralytics package was imported first: {imported}")
        return

    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "ultralytics", ULTRALYTICS / "__init__.py", submodule_search_locations=[str(ULTRALYTICS)]
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load local Ultralytics package at {ULTRALYTICS}")
    package = importlib.util.module_from_spec(spec)
    sys.modules["ultralytics"] = package
    spec.loader.exec_module(package)


install_local_ultralytics()

from ultralytics.models.yolo.detect.train import DetectionTrainer

from hbs_yolov8n.model import HBSDetectionModel


DEFAULT_WEIGHTS = REPO / "yolo_master_deer" / "weights" / "yolov8n.pt"


class YOLOv8nHBSTrainer(DetectionTrainer):
    """Construct the standard YOLOv8n graph with three training-time HBS blocks."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is None:
            raise ValueError("Provide the same YOLOv8n pretrained checkpoint used by the baseline")
        model = HBSDetectionModel("yolov8n.yaml", nc=self.data["nc"], ch=self.data["channels"], verbose=verbose)
        model.names = self.data["names"]
        model.load(weights, verbose=verbose)
        return model


def parse_args() -> argparse.Namespace:
    """Parse paths and the seed while keeping baseline training settings fixed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Linux path to the selected split data.yaml")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Baseline YOLOv8n pretrained weights")
    parser.add_argument("--seed", type=int, default=2026, choices=(88, 2026, 2027))
    parser.add_argument("--epochs", type=int, default=100, help="Total epoch limit, including completed epochs when resuming")
    parser.add_argument("--patience", type=int, default=40, help="Early stopping patience")
    parser.add_argument("--resume", type=Path, default=None, help="Resume from an HBS checkpoint")
    parser.add_argument("--device", default="0")
    parser.add_argument("--name", default=None, help="Run name, defaults to the HBS seed name")
    return parser.parse_args()


def main() -> None:
    """Run the HBS-only experiment with the baseline's fixed hyperparameters."""
    args = parse_args()
    if args.resume and not args.resume.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
    if not args.resume and not args.weights.is_file():
        raise FileNotFoundError(f"YOLOv8n checkpoint not found: {args.weights}")
    run_name = args.name or f"hbs_split123_seed{args.seed}_ep{args.epochs}"
    overrides = {
        "model": str(args.weights.resolve()),
        "data": str(Path(args.data).resolve()),
        "task": "detect",
        "epochs": args.epochs,
        "patience": args.patience,
        "batch": 8,
        "imgsz": 960,
        "save_period": -1,
        "cache": False,
        "device": args.device,
        "workers": 4,
        "seed": args.seed,
        "deterministic": True,
        "single_cls": False,
        "rect": False,
        "resume": False,
        "optimizer": "AdamW",
        "lr0": 5e-5,
        "lrf": 0.01,
        "momentum": 0.9,
        "weight_decay": 0.001,
        "warmup_epochs": 5.0,
        "warmup_momentum": 0.8,
        "warmup_bias_lr": 0.1,
        "cos_lr": True,
        "nbs": 64,
        "freeze": 0,
        "dropout": 0.0,
        "fraction": 1.0,
        "multi_scale": 0.0,
        "compile": False,
        "profile": False,
        "amp": True,
        "box": 7.5,
        "cls": 0.5,
        "cls_pw": 0.0,
        "dfl": 0.0,
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "degrees": 0.0,
        "translate": 0.1,
        "scale": 0.5,
        "shear": 0.0,
        "perspective": 0.0,
        "flipud": 0.0,
        "fliplr": 0.5,
        "bgr": 0.0,
        "mosaic": 1.0,
        "mixup": 0.0,
        "cutmix": 0.0,
        "copy_paste": 0.1,
        "copy_paste_mode": "flip",
        "auto_augment": "randaugment",
        "erasing": 0.4,
        "close_mosaic": 10,
        "val": True,
        "split": "val",
        "conf": None,
        "iou": 0.7,
        "max_det": 300,
        "save_json": False,
        "plots": True,
        "project": str((HERE / "runs").resolve()),
        "name": run_name,
        "save_dir": str((HERE / "runs" / run_name).resolve()),
        "exist_ok": False,
        "pretrained": True,
        "cls_remap": True,
        "resume": str(args.resume.resolve()) if args.resume else False,
        "save": True,
    }
    YOLOv8nHBSTrainer(overrides=overrides).train()


if __name__ == "__main__":
    main()
