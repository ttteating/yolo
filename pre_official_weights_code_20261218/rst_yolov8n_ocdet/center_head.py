"""Center heatmap auxiliary head for the YOLOv8n RST detector."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules.conv import Conv, DWConv
from ultralytics.nn.modules.head import Detect


class CenterDetect(Detect):
    """YOLO detection head with an optional training-only center heatmap."""

    def __init__(
        self,
        nc: int = 80,
        center_stride: int = 8,
        reg_max: int = 16,
        end2end: bool = False,
        ch: tuple = (),
    ):
        if center_stride not in (4, 8):
            raise ValueError(f"center_stride must be 4 or 8, got {center_stride}")
        if len(ch) not in (3, 4):
            raise ValueError(f"CenterDetect expects three detection inputs and optional P2, got {len(ch)}")
        super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch[:3])
        self.center_stride = center_stride
        self.center_enabled = False
        center_channels = 16
        if center_stride == 8:
            self.center_p3 = nn.Sequential(
                Conv(ch[0], center_channels, 1),
                DWConv(center_channels, center_channels, 3),
                nn.Conv2d(center_channels, 1, 1),
            )
            self.center_p2 = None
        else:
            if len(ch) != 4:
                raise ValueError("Stride 4 center heatmaps require the P2 feature as a fourth input")
            self.center_p3_reduce = Conv(ch[0], 8, 1)
            self.center_p2_reduce = Conv(ch[3], 8, 1)
            self.center_dw = DWConv(16, 16, 3)
            self.center_output = nn.Conv2d(16, 1, 1)
            self.center_p3 = None
            self.center_p2 = ch[3]
        self._init_center_output()

    def _init_center_output(self):
        """Initialize the heatmap bias to a low foreground prior."""
        output = self.center_p3[-1] if self.center_stride == 8 else self.center_output
        nn.init.normal_(output.weight, mean=0.0, std=0.01)
        nn.init.constant_(output.bias, math.log(0.01 / 0.99))

    def forward_head(self, x, box_head=None, cls_head=None):
        """Compute the native detector outputs and the training heatmap."""
        if box_head is None or cls_head is None:
            return {}
        detection_features = x[: self.nl]
        predictions = super().forward_head(detection_features, box_head=box_head, cls_head=cls_head)
        if not self.training and not self.center_enabled:
            return predictions
        if self.center_stride == 8:
            predictions["center_logits"] = self.center_p3(detection_features[0])
        else:
            p3_feature = detection_features[0]
            p3_feature = self.center_p3_reduce(p3_feature)
            p2_feature = self.center_p2_reduce(x[self.nl])
            p3_feature = F.interpolate(p3_feature, size=p2_feature.shape[-2:], mode="bilinear", align_corners=False)
            predictions["center_logits"] = self.center_output(self.center_dw(torch.cat((p2_feature, p3_feature), 1)))
        return predictions

    def forward(self, x):
        """Return standard YOLO inference outputs and heatmap logits during training."""
        return super().forward(x)

    def forward_center_only(self, features):
        """Evaluate the auxiliary branch from detector feature maps."""
        if self.center_stride == 8:
            return self.center_p3(features[0])
        p3_feature = self.center_p3_reduce(features[0])
        p2_feature = self.center_p2_reduce(features[3])
        p3_feature = F.interpolate(p3_feature, size=p2_feature.shape[-2:], mode="bilinear", align_corners=False)
        return self.center_output(self.center_dw(torch.cat((p2_feature, p3_feature), 1)))
