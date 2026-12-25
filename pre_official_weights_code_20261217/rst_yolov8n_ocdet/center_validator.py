"""Validation hook for center-supervised YOLO models."""

from __future__ import annotations

from ultralytics.models.yolo.detect.val import DetectionValidator

from rst_yolov8n_ocdet.center_head import CenterDetect


class RSTCenterValidator(DetectionValidator):
    """Enable the auxiliary heatmap only while the training validator runs."""

    def __call__(self, trainer=None, model=None):
        head = None
        if trainer is not None:
            model = trainer.ema.ema if trainer.ema is not None else trainer.model
            head = next((module for module in model.modules() if isinstance(module, CenterDetect)), None)
            if head is None:
                raise RuntimeError("CenterDetect is missing from the validation model")
            head.center_enabled = True
        try:
            return super().__call__(trainer=trainer, model=model)
        finally:
            if head is not None:
                head.center_enabled = False
