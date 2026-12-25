"""Training-time HBS integration for the unmodified YOLOv8 detection graph."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from ultralytics.nn.tasks import DetectionModel


class DNResBlock(nn.Module):
    """Bottleneck residual smoother used by the HBS training branch."""

    def __init__(self, channels: int, stride: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 1)
        kernel_size = (int(math.log2(stride)) // 2 * 2) + 1
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(channels, hidden, kernel_size, padding=padding, bias=True)
        self.activation = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(hidden, channels, kernel_size, padding=padding, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the input plus the learned bottleneck convolutional residual."""
        return x + self.conv2(self.activation(self.conv1(x)))


class HBSDetectionModel(DetectionModel):
    """Apply GT-masked HBS to P3/P4/P5 only while calculating training loss."""

    detect_from = (15, 18, 21)
    feature_strides = (8, 16, 32)
    feature_channels = (64, 128, 256)

    def __init__(self, cfg="yolov8n.yaml", ch=3, nc=None, verbose=True):
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        detect = self.model[-1]
        if tuple(detect.f) != self.detect_from or tuple(self.stride.tolist()) != self.feature_strides:
            raise RuntimeError("HBS expects the standard YOLOv8n P3/P4/P5 detection wiring")
        actual_channels = tuple(module.cv2.conv.out_channels for module in self.model if module.i in self.detect_from)
        if actual_channels != self.feature_channels:
            raise RuntimeError(f"Unexpected YOLOv8n detection channels: {actual_channels}")
        self.hbs = nn.ModuleList(
            DNResBlock(channels, stride) for channels, stride in zip(self.feature_channels, self.feature_strides)
        )

    @staticmethod
    def _target_mask(batch: dict, feature: torch.Tensor) -> torch.Tensor:
        """Rasterize normalized xywh labels into a mask at one feature resolution."""
        batch_size = feature.shape[0]
        image_height, image_width = batch["img"].shape[-2:]
        mask = torch.zeros((batch_size, 1, image_height, image_width), dtype=torch.float32)
        boxes = batch["bboxes"].detach().float().cpu().tolist()
        batch_indices = batch["batch_idx"].view(-1).detach().long().cpu().tolist()
        for box, batch_index in zip(boxes, batch_indices):
            center_x, center_y, box_width, box_height = box
            x1 = max(0, min(image_width, math.floor((center_x - box_width / 2) * image_width)))
            y1 = max(0, min(image_height, math.floor((center_y - box_height / 2) * image_height)))
            x2 = max(0, min(image_width, math.ceil((center_x + box_width / 2) * image_width)))
            y2 = max(0, min(image_height, math.ceil((center_y + box_height / 2) * image_height)))
            if x2 > x1 and y2 > y1:
                mask[batch_index, 0, y1:y2, x1:x2] = 1
        return F.interpolate(mask.to(feature.device), size=feature.shape[-2:], mode="nearest").to(feature.dtype)

    def _predict_with_hbs(self, image: torch.Tensor, batch: dict):
        """Run the base graph and replace Detect inputs with masked HBS features."""
        outputs = []
        x = image
        for module in self.model:
            if module.f != -1:
                x = (
                    outputs[module.f]
                    if isinstance(module.f, int)
                    else [x if index == -1 else outputs[index] for index in module.f]
                )
            if module.i == self.model[-1].i:
                features = [outputs[self.detect_from[0]], outputs[self.detect_from[1]], outputs[self.detect_from[2]]]
                enhanced = []
                for feature, smoother in zip(features, self.hbs):
                    target_mask = self._target_mask(batch, feature)
                    background_mask = 1 - target_mask
                    smoothed_background = smoother(feature * background_mask)
                    enhanced.append(smoothed_background * background_mask + feature * target_mask)
                x = enhanced
            x = module(x)
            outputs.append(x if module.i in self.save else None)
        return x

    def loss(self, batch: dict, preds=None):
        """Compute standard YOLOv8 loss over GT-masked HBS training features."""
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        if preds is None:
            preds = self._predict_with_hbs(batch["img"], batch) if self.training else self.predict(batch["img"])
        return self.criterion(preds, batch)
