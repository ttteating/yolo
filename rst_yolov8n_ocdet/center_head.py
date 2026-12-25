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
        # Keep the shared detector's RNG sequence identical to the plain RST model.
        with torch.random.fork_rng(devices=[]):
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
        """Compute detection and center logits from the same P3 classification feature."""
        detection_features = x[: self.nl]
        if box_head is None or cls_head is None or not (self.training or self.center_enabled):
            return super().forward_head(detection_features, box_head=box_head, cls_head=cls_head)

        batch_size = x[0].shape[0]
        boxes = [
            head(feature).reshape(batch_size, 4 * self.reg_max, -1)
            for head, feature in zip(box_head, detection_features)
        ]
        # Run the shared P3 stem once so its BatchNorm updates only once per batch.
        p3_stem, *p3_tail = cls_head[0]
        p3_feature = p3_stem(x[0])
        p3_scores = p3_feature
        for layer in p3_tail:
            p3_scores = layer(p3_scores)
        scores = [p3_scores]
        scores.extend(cls_head[i](x[i]) for i in range(1, self.nl))
        return {
            "boxes": torch.cat(boxes, dim=-1),
            "scores": torch.cat([score.reshape(batch_size, self.nc, -1) for score in scores], dim=-1),
            "feats": detection_features,
            "center_logits": self._center_logits(p3_feature, x),
        }

    def _center_logits(self, p3_feature, features):
        if self.center_stride == 8:
            return self.center_p3(p3_feature)
        p3_feature = self.center_p3_reduce(p3_feature)
        p2_feature = self.center_p2_reduce(features[self.nl])
        p3_feature = F.interpolate(p3_feature, size=p2_feature.shape[-2:], mode="bilinear", align_corners=False)
        return self.center_output(self.center_dw(torch.cat((p2_feature, p3_feature), 1)))

    def forward_center_only(self, features):
        """Evaluate the auxiliary branch from detector feature maps."""
        return self._center_logits(self.cv3[0][0](features[0]), features)
