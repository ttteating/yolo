"""Train the YOLOv8n+RST model with OCDet center heatmap supervision."""

from __future__ import annotations

import argparse
import json
import sys
from copy import copy
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
PRE_OFFICIAL = HERE.parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(PRE_OFFICIAL))

from rst_yolov8n import train as rst_train
from rst_yolov8n_ocdet import install_center_detect

install_center_detect()

from ultralytics.engine.trainer import unwrap_model
from ultralytics.models.yolo.detect.train import DetectionTrainer

from rst_yolov8n_ocdet.center_head import CenterDetect
from rst_yolov8n_ocdet.center_model import RSTCenterModel
from rst_yolov8n_ocdet.center_validator import RSTCenterValidator


class RSTCenterTrainer(DetectionTrainer):
    """Construct the selected heatmap model and retain YOLO's detection trainer."""

    center_stride = 8

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_callback("on_train_epoch_start", set_center_gain)

    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is None:
            raise ValueError("A trained YOLOv8n+RST checkpoint is required for center fine-tuning")
        model_cfg = HERE / f"yolov8n-rst-center-p{2 if self.center_stride == 4 else 3}.yaml"
        model = RSTCenterModel(str(model_cfg), nc=self.data["nc"], ch=self.data["channels"], verbose=verbose)
        self.pretrained_report = transfer_center_weights(weights, model)
        model.names = self.data["names"]
        return model

    def get_validator(self):
        self.loss_names = "box_loss", "cls_loss", "dfl_loss", "center_loss"
        return RSTCenterValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )


class RSTCenterP2Trainer(RSTCenterTrainer):
    """Train the stride 4 P2 center heatmap variant."""

    center_stride = 4


def set_center_gain(trainer):
    """Warm up the center loss over five epochs for the model and its EMA copy."""
    gain = 0.1 * min(1.0, (trainer.epoch + 1) / 5)
    models = [unwrap_model(trainer.model)]
    if getattr(trainer, "ema", None) is not None and trainer.ema.ema is not None:
        models.append(trainer.ema.ema)
    for model in models:
        model.center_gain = gain
        criterion = getattr(model, "criterion", None)
        if criterion is not None:
            criterion.center_gain = gain


def transfer_center_weights(source, target):
    """Copy an RST checkpoint into the matching center model and verify every tensor."""
    from ultralytics.nn.tasks import DetectionModel

    if not isinstance(source, DetectionModel) or len(source.model) != 25:
        raise ValueError("Expected a YOLOv8n+RST checkpoint with 25 top-level layers")
    if isinstance(source.model[-1], CenterDetect):
        raise TypeError("Use a standard RST detector checkpoint without a center head for initialization")
    if source.model[-1].f != [22, 23, 21] or source.stride.tolist() != [8.0, 16.0, 32.0]:
        raise ValueError("The source checkpoint does not match the P3/P4 RST detector")
    if sum(isinstance(module, rst_train.RST) for module in source.modules()) != 2:
        raise ValueError("The source checkpoint must contain the two P3/P4 RST modules")
    source_state = source.float().state_dict()
    target_state = target.state_dict()
    ignored_buffers = [key for key in source_state if key == "_mixture_loss_ema_buf"]
    transferable_state = {key: value for key, value in source_state.items() if key not in ignored_buffers}
    transferred = {
        key: value
        for key, value in transferable_state.items()
        if key in target_state and target_state[key].shape == value.shape
    }
    missing, unexpected = target.load_state_dict(transferred, strict=False)
    allowed_missing = (
        "model.24.center_p3.",
        "model.24.center_p3_reduce.",
        "model.24.center_p2_reduce.",
        "model.24.center_dw.",
        "model.24.center_output.",
    )
    if unexpected or any(not key.startswith(allowed_missing) for key in missing):
        raise RuntimeError(f"Unexpected RST center transfer result: missing={missing}, unexpected={unexpected}")
    skipped = sorted(set(transferable_state) - set(transferred))
    if skipped:
        raise RuntimeError(f"RST source tensors failed to transfer: {skipped[:12]}")
    for key, value in transferred.items():
        if not torch.equal(target_state[key], value.to(device=target_state[key].device, dtype=target_state[key].dtype)):
            raise RuntimeError(f"Transferred RST tensor verification failed: {key}")
    return {
        "source_tensors": len(source_state),
        "transferred_tensors": len(transferred),
        "ignored_source_buffers": ignored_buffers,
        "new_center_parameters": list(missing),
    }


def read_rst_source_manifest(weights_path):
    """Verify that the source RST checkpoint came from the official YOLOv8n experiment."""
    manifest_path = weights_path.parent.parent / "run_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing RST source run manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("model_choice") != "yolov8n_rst":
        raise ValueError(f"Unexpected RST source model choice: {manifest.get('model_choice')}")
    official_weights = Path(manifest["weights"]).resolve()
    if not official_weights.is_file():
        raise FileNotFoundError(f"Missing official YOLOv8n source checkpoint: {official_weights}")
    if rst_train.sha256(official_weights) != manifest["weights_sha256"]:
        raise ValueError(f"Official YOLOv8n checkpoint hash mismatch: {official_weights}")
    model_yaml = REPO / "rst_yolov8n" / "yolov8n-rst.yaml"
    if rst_train.sha256(model_yaml) != manifest["model_yaml_sha256"]:
        raise ValueError(f"RST model YAML hash mismatch: {model_yaml}")
    return manifest_path, manifest


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="YOLOv8n+RST checkpoint")
    parser.add_argument("--center-stride", type=int, choices=(4, 8), default=8)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr0", type=float, default=5e-5)
    parser.add_argument("--mosaic", type=float, default=1.0)
    parser.add_argument("--close-mosaic", type=int, default=10)
    parser.add_argument("--project", type=Path, default=HERE / "runs")
    parser.add_argument("--name", required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    data_path, weights_path = args.data.resolve(), args.weights.resolve()
    if not data_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"Missing dataset YAML or RST checkpoint: {data_path}, {weights_path}")
    dataset = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    if not isinstance(dataset.get("names"), dict) or len(dataset["names"]) != 1:
        raise ValueError("Center fine-tuning expects the one-class deer dataset")

    from ultralytics.nn.tasks import DetectionModel, load_checkpoint

    cfg = HERE / f"yolov8n-rst-center-p{2 if args.center_stride == 4 else 3}.yaml"
    target = RSTCenterModel(str(cfg), nc=len(dataset["names"]), verbose=False)
    head = target.model[-1]
    if not isinstance(head, CenterDetect) or head.center_stride != args.center_stride:
        raise RuntimeError("The configured center head does not match --center-stride")
    if target.stride.tolist() != [8.0, 16.0, 32.0]:
        raise RuntimeError(f"Unexpected detection strides: {target.stride.tolist()}")
    if args.center_stride == 4 and 2 not in target.save:
        raise RuntimeError("The P2 heatmap model must preserve backbone layer 2")
    source_manifest_path, source_manifest = read_rst_source_manifest(weights_path)
    source, _ = load_checkpoint(str(weights_path))
    if not isinstance(source, DetectionModel) or len(source.model) != 25:
        raise ValueError("The source checkpoint must be a YOLOv8n+RST model with 25 top-level layers")
    transfer_report = transfer_center_weights(source, target)
    print(
        yaml.safe_dump(
            {
                "model_yaml": str(cfg),
                "detect_from": head.f,
                "stride": target.stride.tolist(),
                "center_stride": head.center_stride,
                "pretrained_mapping": transfer_report,
                "weights_sha256": rst_train.sha256(weights_path),
            },
            sort_keys=False,
        )
    )
    if args.dry_run:
        return

    from ultralytics import YOLO

    model = YOLO(str(cfg), task="detect")
    model.train(
        trainer=RSTCenterP2Trainer if args.center_stride == 4 else RSTCenterTrainer,
        data=str(data_path),
        epochs=args.epochs,
        patience=20,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=0.01,
        momentum=0.9,
        weight_decay=0.001,
        warmup_epochs=5.0,
        cos_lr=True,
        nbs=64,
        freeze=0,
        amp=True,
        dfl=0.0,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        copy_paste=0.1,
        fliplr=0.5,
        scale=0.5,
        cache=False,
        project=str(args.project.resolve()),
        name=args.name,
        exist_ok=False,
        pretrained=str(weights_path),
        resume=False,
        save=True,
        val=True,
        plots=True,
    )
    save_dir = Path(model.trainer.save_dir)
    manifest = {
        "model_choice": "yolov8n_rst_ocdet_center",
        "architecture": "YOLOv8n+RST with P3 classification-shared center heatmap supervision",
        "center_stride": args.center_stride,
        "model_yaml": str(cfg),
        "model_yaml_sha256": rst_train.sha256(cfg),
        "weights": str(weights_path),
        "weights_sha256": rst_train.sha256(weights_path),
        "rst_source": {
            "manifest": str(source_manifest_path),
            "manifest_sha256": rst_train.sha256(source_manifest_path),
            "model_choice": source_manifest["model_choice"],
            "official_weights": source_manifest["weights"],
            "official_weights_sha256": source_manifest["weights_sha256"],
        },
        "data": str(data_path),
        "data_sha256": rst_train.sha256(data_path),
        "train_args": dict(vars(model.trainer.args)),
        "pretrained_mapping": getattr(model.trainer, "pretrained_report", transfer_report),
        "center_loss": {
            "initial_gain": 0.02,
            "maximum_gain": 0.10,
            "warmup_epochs": 5,
            "alpha": 0.90,
            "gamma": 2,
            "background_gain": 16,
        },
        "rst_blocks": sum(isinstance(module, rst_train.RST) for module in model.trainer.model.modules()),
    }
    (save_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Training complete: {save_dir}")


if __name__ == "__main__":
    main()
