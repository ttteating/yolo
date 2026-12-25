"""Detection model that adds the OCDet center-map loss."""

from __future__ import annotations

from ultralytics.nn.mixture_loss import build_composite_criterion
from ultralytics.nn.tasks import DetectionModel

from rst_yolov8n_ocdet.center_loss import RSTCenterLoss


class RSTCenterModel(DetectionModel):
    """YOLOv8n+RST model with optional P3/P2 center-map supervision."""

    def init_criterion(self):
        """Create native YOLO losses and attach center supervision."""
        native = RSTCenterLoss(
            self,
            center_gain=float(getattr(self, "center_gain", 0.1)),
            center_alpha=float(getattr(self, "center_alpha", 0.90)),
            center_gamma=float(getattr(self, "center_gamma", 2.0)),
            background_gain=float(getattr(self, "center_background_gain", 16.0)),
        )
        return build_composite_criterion(self, native)
