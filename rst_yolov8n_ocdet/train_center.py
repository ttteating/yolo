"""Train the YOLOv8n+RST model with OCDet center heatmap supervision."""

from __future__ import annotations

import sys
from copy import copy
from pathlib import Path
from typing import ClassVar

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from rst_yolov8n import train as rst_train
from rst_yolov8n_ocdet import install_center_detect

install_center_detect()

from rst_yolov8n_ocdet.center_model import RSTCenterModel
from rst_yolov8n_ocdet.center_validator import RSTCenterValidator
from ultralytics.engine.trainer import unwrap_model


class RSTCenterTrainer(rst_train.YOLOv8nRSTTrainer):
    """Construct the selected heatmap model and retain YOLO's detection trainer."""

    center_stride = 8
    model_cfg = HERE / "yolov8n-rst-center-p3.yaml"
    model_type = RSTCenterModel
    center_loss: ClassVar[dict] = {
        "initial_gain": 0.02,
        "maximum_gain": 0.10,
        "warmup_epochs": 5,
        "alpha": 0.90,
        "gamma": 2.0,
        "background_gain": 16,
    }
    center_prefixes = ("model.24.center_p3.",)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_callback("on_train_epoch_start", set_center_gain)

    def build_pretrained_model(self, weights, names, channels, verbose=False):
        model = super().build_pretrained_model(weights, names, channels, verbose)
        model.center_gain = self.center_loss["initial_gain"]
        model.center_alpha = self.center_loss["alpha"]
        model.center_gamma = self.center_loss["gamma"]
        model.center_background_gain = self.center_loss["background_gain"]
        return model

    def get_validator(self):
        self.loss_names = "box_loss", "cls_loss", "dfl_loss", "center_loss"
        return RSTCenterValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )


class RSTCenterP2Trainer(RSTCenterTrainer):
    """Train the stride 4 P2 center heatmap variant."""

    center_stride = 4
    model_cfg = HERE / "yolov8n-rst-center-p2.yaml"
    detect_from = (22, 23, 21, 2)
    center_prefixes = (
        "model.24.center_p3_reduce.",
        "model.24.center_p2_reduce.",
        "model.24.center_dw.",
        "model.24.center_output.",
    )


def set_center_gain(trainer):
    """Warm up the center loss over five epochs for the model and its EMA copy."""
    plan = trainer.center_loss
    gain = plan["maximum_gain"] * min(1.0, (trainer.epoch + 1) / plan["warmup_epochs"])
    models = [unwrap_model(trainer.model)]
    if getattr(trainer, "ema", None) is not None and trainer.ema.ema is not None:
        models.append(trainer.ema.ema)
    for model in models:
        model.center_gain = gain
        criterion = getattr(model, "criterion", None)
        if criterion is not None:
            criterion.center_gain = gain


def main():
    from rst_yolov8n.protocol import run_experiment

    run_experiment(RSTCenterTrainer, HERE, "yolov8n_rst_ocdet_center", p2_trainer=RSTCenterP2Trainer)


if __name__ == "__main__":
    main()
