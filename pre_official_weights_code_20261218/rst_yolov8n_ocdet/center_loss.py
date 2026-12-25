"""Online GC and small-object heatmap supervision for RST."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ultralytics.utils.loss import v8DetectionLoss


def _draw_box_heatmap(heatmap, peak_weight, centers, boxes, batch_indices, stride, image_height, image_width):
    """Draw one GC or Gaussian target per box into a batched heatmap."""
    batch_size, _, map_height, map_width = heatmap.shape
    device = heatmap.device
    for index in range(boxes.shape[0]):
        x1, y1, x2, y2 = boxes[index].unbind()
        batch_index = int(batch_indices[index])
        center_x, center_y = centers[index]
        center_col = int(torch.floor(center_x / stride).clamp(0, map_width - 1))
        center_row = int(torch.floor(center_y / stride).clamp(0, map_height - 1))
        width = (x2 - x1).clamp(min=0)
        height = (y2 - y1).clamp(min=0)
        if not torch.isfinite(boxes[index]).all() or width <= 0 or height <= 0:
            continue

        small = (width < 32 and height < 32) or min(float(width), float(height)) < 2 * stride
        if small:
            same_image = (batch_indices == batch_index)
            same_image[index] = False
            other_centers = centers[same_image]
            if other_centers.shape[0] > 1:
                distances = (other_centers - centers[index]).abs().amax(dim=1)
                nearest = float(distances.min())
            elif other_centers.shape[0] == 1:
                nearest = float((other_centers[0] - centers[index]).abs().amax())
            else:
                nearest = math.inf
            radius_limit = max(0, math.floor((nearest / stride - 1) / 2)) if math.isfinite(nearest) else 3
            initial_radius = min(3, max(1, math.floor(min(float(width), float(height)) / (2 * stride))))
            radius = min(initial_radius, radius_limit)
            sigma = max(0.5, (2 * radius + 1) / 6)
            row_start, row_end = max(0, center_row - radius), min(map_height, center_row + radius + 1)
            col_start, col_end = max(0, center_col - radius), min(map_width, center_col + radius + 1)
            rows = torch.arange(row_start, row_end, device=device, dtype=torch.float32)
            cols = torch.arange(col_start, col_end, device=device, dtype=torch.float32)
            distances_squared = (rows[:, None] - center_row).square() + (cols[None, :] - center_col).square()
            values = torch.exp(-distances_squared / (2 * sigma**2))
        else:
            col_start = max(0, int(torch.floor(x1 / stride)))
            row_start = max(0, int(torch.floor(y1 / stride)))
            col_end = min(map_width, int(torch.ceil(x2 / stride)))
            row_end = min(map_height, int(torch.ceil(y2 / stride)))
            if row_start >= row_end or col_start >= col_end:
                continue
            rows = (torch.arange(row_start, row_end, device=device, dtype=torch.float32) + 0.5) * stride
            cols = (torch.arange(col_start, col_end, device=device, dtype=torch.float32) + 0.5) * stride
            left = (cols[None, :] - x1).clamp(min=0)
            right = (x2 - cols[None, :]).clamp(min=0)
            top = (rows[:, None] - y1).clamp(min=0)
            bottom = (y2 - rows[:, None]).clamp(min=0)
            horizontal = (torch.minimum(left, right) / torch.maximum(left, right).clamp(min=1e-6)).sqrt()
            vertical = (torch.minimum(top, bottom) / torch.maximum(top, bottom).clamp(min=1e-6)).sqrt()
            values = horizontal * vertical
            inside = (rows[:, None] >= y1) & (rows[:, None] <= y2) & (cols[None, :] >= x1) & (cols[None, :] <= x2)
            values = values * inside
            minimum, maximum = values.min(), values.max()
            if maximum - minimum > 1e-6:
                values = (values - minimum) / (maximum - minimum)
            values = values.clamp(max=0.85)

        target = heatmap[batch_index, 0, row_start:row_end, col_start:col_end]
        target.copy_(torch.maximum(target, values))
        peak_weight[batch_index, 0, center_row, center_col] = max(
            float(peak_weight[batch_index, 0, center_row, center_col]), 2.0 if small else 1.0
        )
        heatmap[batch_index, 0, center_row, center_col] = 1.0


def build_center_targets(batch, shape, stride, device):
    """Create stride-specific GC and size-adaptive center heatmaps from augmented YOLO labels."""
    batch_size, _, map_height, map_width = shape
    image_height, image_width = map_height * stride, map_width * stride
    heatmap = torch.zeros(shape, device=device, dtype=torch.float32)
    peak_weight = torch.ones(shape, device=device, dtype=torch.float32)
    if batch["bboxes"].numel() == 0:
        return heatmap, peak_weight

    normalized = batch["bboxes"].to(device=device, dtype=torch.float32)
    class_ids = batch["cls"].reshape(-1).to(device=device)
    batch_indices = batch["batch_idx"].reshape(-1).to(device=device, dtype=torch.long)
    valid = (
        torch.isfinite(normalized).all(dim=1)
        & (normalized[:, 2] > 0)
        & (normalized[:, 3] > 0)
        & (class_ids == 0)
        & (batch_indices >= 0)
        & (batch_indices < batch_size)
    )
    normalized, batch_indices = normalized[valid], batch_indices[valid]
    if normalized.numel() == 0:
        return heatmap, peak_weight

    scale = normalized.new_tensor((image_width, image_height, image_width, image_height))
    xywh = normalized * scale
    centers = xywh[:, :2]
    half_size = xywh[:, 2:] / 2
    boxes = torch.cat((centers - half_size, centers + half_size), dim=1)
    boxes[:, 0::2].clamp_(0, image_width)
    boxes[:, 1::2].clamp_(0, image_height)
    valid_area = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes, batch_indices, centers = boxes[valid_area], batch_indices[valid_area], centers[valid_area]
    centers[:, 0].clamp_(0, image_width - 1e-4)
    centers[:, 1].clamp_(0, image_height - 1e-4)
    _draw_box_heatmap(heatmap, peak_weight, centers, boxes, batch_indices, stride, image_height, image_width)
    return heatmap, peak_weight


def balanced_continuous_focal_elements(logits, targets, alpha=0.90, gamma=2.0):
    """Return unreduced balanced continuous focal loss values."""
    logits = logits.float()
    targets = targets.float()
    probabilities = logits.sigmoid()
    cross_entropy = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    balance = alpha * targets + (1 - alpha) * (1 - targets)
    return balance * (probabilities - targets).abs().pow(gamma) * cross_entropy


class RSTCenterLoss(v8DetectionLoss):
    """Combine the native YOLO losses with a P3 or P2 center-map loss."""

    def __init__(self, model, center_gain=0.1, center_alpha=0.90, center_gamma=2.0, background_gain=16.0):
        super().__init__(model)
        self.center_gain = center_gain
        self.center_alpha = center_alpha
        self.center_gamma = center_gamma
        self.background_gain = background_gain
        self.center_head = model.model[-1]

    def __call__(self, preds, batch):
        native_loss, native_items = super().__call__(preds, batch)
        prediction_dict = preds[1] if isinstance(preds, tuple) else preds
        center_logits = prediction_dict.get("center_logits")
        if center_logits is None:
            center_logits = self.center_head.forward_center_only(prediction_dict["feats"])

        targets, peak_weight = build_center_targets(
            batch, center_logits.shape, self.center_head.center_stride, center_logits.device
        )
        elements = balanced_continuous_focal_elements(
            center_logits, targets, alpha=self.center_alpha, gamma=self.center_gamma
        )
        positive_weight = targets * peak_weight
        negative_weight = 1 - targets
        positive = (positive_weight * elements).flatten(1).sum(1) / positive_weight.flatten(1).sum(1).clamp(min=1)
        negative = (
            negative_weight * elements
        ).flatten(1).sum(1) / negative_weight.flatten(1).sum(1).clamp(min=1)
        center_loss = (positive + self.background_gain * negative).mean()
        gain = self.center_gain
        scaled_center_loss = gain * center_loss * prediction_dict["boxes"].shape[0]
        total_loss = torch.cat((native_loss.reshape(-1), scaled_center_loss.reshape(1)))
        loss_items = torch.cat((native_items, (gain * center_loss).detach().reshape(1)))
        return total_loss, loss_items
