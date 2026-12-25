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
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from rst_yolov8n import train as rst_train
from rst_yolov8n_ocdet import install_center_detect

install_center_detect()
from rst_yolov8n_ocdet.center_head import CenterDetect
from rst_yolov8n_ocdet.center_model import RSTCenterModel
from rst_yolov8n_ocdet.center_validator import RSTCenterValidator
from ultralytics.engine.trainer import unwrap_model
from ultralytics.models.yolo.detect.train import DetectionTrainer


class RSTCenterTrainer(DetectionTrainer):
    center_stride = 8

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_callback("on_train_epoch_start", set_center_gain)

    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is None:
            raise ValueError("The official YOLOv8n checkpoint is required for initialization")
        cfg = HERE / f"yolov8n-rst-center-p{2 if self.center_stride == 4 else 3}.yaml"
        model = RSTCenterModel(str(cfg), nc=self.data["nc"], ch=self.data["channels"], verbose=verbose)
        self.pretrained_report = transfer_center_weights(weights, model)
        model.names = self.data["names"]
        return model

    def get_validator(self):
        self.loss_names = "box_loss", "cls_loss", "dfl_loss", "center_loss"
        return RSTCenterValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )


class RSTCenterP2Trainer(RSTCenterTrainer):
    center_stride = 4


def set_center_gain(trainer):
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
    from ultralytics.nn.tasks import DetectionModel

    if not isinstance(source, DetectionModel) or len(source.model) != 23:
        raise ValueError("Expected the official YOLOv8n checkpoint with 23 top-level layers")
    source_head = source.model[-1]
    if (
        source.model[0].conv.out_channels != 16
        or source_head.nc != 80
        or source_head.reg_max != 16
        or source.end2end
    ):
        raise ValueError("Source checkpoint is not a standard 80-class YOLOv8n detector")
    if source_head.f != [15, 18, 21] or source.stride.tolist() != [8.0, 16.0, 32.0]:
        raise ValueError("Unexpected official YOLOv8n detection wiring or strides")
    if sum(isinstance(module, rst_train.RST) for module in target.modules()) != 2:
        raise ValueError("Target must contain the two configured P3/P4 RST modules")
    if not isinstance(target.model[-1], CenterDetect) or target.model[-1].center_stride != 8:
        raise ValueError("Target must contain the configured stride-8 center head")

    source_state = source.float().state_dict()
    target_state = target.state_dict()
    transferred = {}
    skipped_source = {}
    incompatible_classifier = set()
    for key, value in source_state.items():
        if key == "_mixture_loss_ema_buf":
            skipped_source[key] = "training statistic"
            continue
        target_key = key.replace("model.22.", "model.24.", 1) if key.startswith("model.22.") else key
        if target_key not in target_state:
            raise RuntimeError(f"No matching target tensor for official checkpoint key {key}")
        if target_state[target_key].shape == value.shape:
            transferred[target_key] = value
        elif key.startswith("model.22.cv3."):
            incompatible_classifier.add(target_key)
            skipped_source[key] = "80-class COCO classifier has a different shape from the deer classifier"
        else:
            raise RuntimeError(
                f"Incompatible shared tensor {key}: {tuple(value.shape)} -> {tuple(target_state[target_key].shape)}"
            )

    missing, unexpected = target.load_state_dict(transferred, strict=False)
    allowed_new_modules = ("model.22.", "model.23.", "model.24.center_")
    if unexpected or any(
        key not in incompatible_classifier and not key.startswith(allowed_new_modules) for key in missing
    ):
        raise RuntimeError(f"Unexpected official checkpoint transfer result: missing={missing}, unexpected={unexpected}")
    for key, value in transferred.items():
        if not torch.equal(target_state[key], value.to(device=target_state[key].device, dtype=target_state[key].dtype)):
            raise RuntimeError(f"Transferred official checkpoint tensor verification failed: {key}")

    parameter_names = set(dict(target.named_parameters()))
    new_rst = sorted(key for key in missing if key.startswith(("model.22.", "model.23.")))
    new_center = sorted(key for key in missing if key.startswith("model.24.center_"))
    return {
        "source": "official YOLOv8n checkpoint",
        "source_tensors": len(source_state),
        "transferred_tensors": len(transferred),
        "transferred_parameter_tensors": len(parameter_names & transferred.keys()),
        "transferred_parameter_elements": sum(target_state[key].numel() for key in parameter_names & transferred.keys()),
        "untransferred_source_tensors": skipped_source,
        "untransferred_target_tensors": sorted(missing),
        "untransferred_target_parameters": sorted(parameter_names.intersection(missing)),
        "detect_layer_mapping": "official model.22 -> target model.24",
        "initialization": {
            "rst": {"tensors": new_rst, "method": "Existing RST module initialization"},
            "center": {"tensors": new_center, "method": "Existing CenterDetect initialization"},
            "deer_classifier": {
                "tensors": sorted(incompatible_classifier),
                "method": "Native one-class Detect initialization for COCO-incompatible classifier tensors",
            },
        },
    }


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument(
        "--weights",
        type=Path,
        default=REPO.parent / "yolo_master_deer" / "weights" / "yolov8n.pt",
        help="Official YOLOv8n checkpoint used to initialize the detector",
    )
    p.add_argument("--center-stride", type=int, choices=(4, 8), default=8)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--lr0", type=float, default=5e-5)
    p.add_argument("--mosaic", type=float, default=1.0)
    p.add_argument("--close-mosaic", type=int, default=10)
    p.add_argument("--project", type=Path, default=HERE / "runs")
    p.add_argument("--name", required=True)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main():
    a = parse_args()
    data = a.data.resolve()
    weights = a.weights.resolve()
    if not data.is_file() or not weights.is_file():
        raise FileNotFoundError(f"Missing dataset YAML or official YOLOv8n checkpoint: {data}, {weights}")
    ds = yaml.safe_load(data.read_text(encoding="utf-8"))
    if not isinstance(ds.get("names"), dict) or len(ds["names"]) != 1:
        raise ValueError("Center fine-tuning expects the one-class deer dataset")
    from ultralytics.nn.tasks import DetectionModel, load_checkpoint

    cfg = HERE / f"yolov8n-rst-center-p{2 if a.center_stride == 4 else 3}.yaml"
    target = RSTCenterModel(str(cfg), nc=len(ds["names"]), verbose=False)
    head = target.model[-1]
    if not isinstance(head, CenterDetect) or head.center_stride != a.center_stride:
        raise RuntimeError("The configured center head does not match --center-stride")
    if target.stride.tolist() != [8.0, 16.0, 32.0]:
        raise RuntimeError(f"Unexpected detection strides: {target.stride.tolist()}")
    if a.center_stride == 4 and 2 not in target.save:
        raise RuntimeError("The P2 heatmap model must preserve backbone layer 2")
    source, _ = load_checkpoint(str(weights))
    if not isinstance(source, DetectionModel) or len(source.model) != 23:
        raise ValueError("The source checkpoint must be the official YOLOv8n model with 23 top-level layers")
    report = transfer_center_weights(source, target)
    print(
        yaml.safe_dump(
            {
                "model_yaml": str(cfg),
                "detect_from": head.f,
                "stride": target.stride.tolist(),
                "center_stride": head.center_stride,
                "pretrained_mapping": report,
                "weights_sha256": rst_train.sha256(weights),
            },
            sort_keys=False,
        )
    )
    if a.dry_run:
        return
    from ultralytics import YOLO

    model = YOLO(str(cfg), task="detect")
    model.train(
        trainer=RSTCenterP2Trainer if a.center_stride == 4 else RSTCenterTrainer,
        data=str(data),
        epochs=a.epochs,
        patience=20,
        batch=a.batch,
        imgsz=a.imgsz,
        device=a.device,
        workers=a.workers,
        seed=a.seed,
        optimizer="AdamW",
        lr0=a.lr0,
        lrf=0.01,
        momentum=0.9,
        weight_decay=0.001,
        warmup_epochs=5.0,
        cos_lr=True,
        nbs=64,
        freeze=0,
        amp=True,
        dfl=0.0,
        mosaic=a.mosaic,
        close_mosaic=a.close_mosaic,
        copy_paste=0.1,
        fliplr=0.5,
        scale=0.5,
        cache=False,
        project=str(a.project.resolve()),
        name=a.name,
        exist_ok=False,
        pretrained=str(weights),
        resume=False,
        save=True,
        val=True,
        plots=True,
    )
    save = Path(model.trainer.save_dir)
    manifest = {
        "model_choice": "yolov8n_rst_ocdet_center",
        "architecture": "YOLOv8n+RST with P3 classification-shared center heatmap supervision",
        "center_stride": a.center_stride,
        "model_yaml": str(cfg),
        "model_yaml_sha256": rst_train.sha256(cfg),
        "weights": str(weights),
        "weights_sha256": rst_train.sha256(weights),
        "data": str(data),
        "data_sha256": rst_train.sha256(data),
        "train_args": dict(vars(model.trainer.args)),
        "pretrained_mapping": getattr(model.trainer, "pretrained_report", report),
        "center_loss": {
            "initial_gain": 0.02,
            "maximum_gain": 0.10,
            "warmup_epochs": 5,
            "alpha": 0.90,
            "gamma": 2,
            "background_gain": 16,
        },
        "rst_blocks": sum(isinstance(m, rst_train.RST) for m in model.trainer.model.modules()),
    }
    (save / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
