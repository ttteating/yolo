"""Post-processing filter for duplicate linshe part detections."""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np
import torch

from .core import SAVPEEncoder


def box_iou(box: Sequence[float], boxes: np.ndarray) -> np.ndarray:
    """Compute IoU between one xyxy box and an array of xyxy boxes."""
    box = np.asarray(box, dtype=np.float32)
    boxes = np.asarray(boxes, dtype=np.float32)
    left = np.maximum(box[0], boxes[:, 0])
    top = np.maximum(box[1], boxes[:, 1])
    right = np.minimum(box[2], boxes[:, 2])
    bottom = np.minimum(box[3], boxes[:, 3])
    intersection = np.maximum(0, right - left) * np.maximum(0, bottom - top)
    area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    areas = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    return intersection / np.maximum(area + areas - intersection, 1e-12)


class SAVPEFilter:
    """Apply visual-prompt suppression while preserving independent detections."""

    def __init__(
        self,
        encoder: SAVPEEncoder,
        embeddings: torch.Tensor,
        margin: float = 0.05,
        iou_gate: float = 0.7,
        whole_class: int = 0,
        enabled: bool = True,
    ) -> None:
        if embeddings.ndim != 2 or embeddings.shape[0] < 2:
            raise ValueError("embeddings must have shape (classes, dimension)")
        self.encoder = encoder
        self.embeddings = torch.nn.functional.normalize(embeddings.float(), dim=1).to(encoder.device)
        self.margin = float(margin)
        self.iou_gate = float(iou_gate)
        self.whole_class = int(whole_class)
        self.enabled = bool(enabled)

    def filter_detections(
        self,
        image: np.ndarray,
        boxes: Sequence[Sequence[float]],
        scores: Sequence[float],
        classes: Sequence[int],
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Return a boolean keep mask and per-box diagnostics."""
        boxes_array = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        classes_array = np.asarray(classes, dtype=np.int64)
        keep = np.ones(len(boxes_array), dtype=bool)
        diagnostics = []
        whole_boxes = boxes_array[classes_array == self.whole_class]
        for index, box in enumerate(boxes_array):
            embedding = self.encoder.encode(image, box)
            similarities = embedding @ self.embeddings.T
            part_score = float(similarities[1:].max())
            whole_score = float(similarities[self.whole_class])
            gated = bool(
                whole_boxes.size
                and (
                    box_iou(box, whole_boxes).max() >= self.iou_gate
                    or self._center_inside(box, whole_boxes)
                )
            )
            suppress = bool(
                self.enabled
                and classes_array[index] != self.whole_class
                and gated
                and part_score > whole_score + self.margin
            )
            keep[index] = not suppress
            diagnostics.append(
                {
                    "index": index,
                    "whole_similarity": whole_score,
                    "part_similarity": part_score,
                    "spatial_gate": gated,
                    "suppressed": suppress,
                }
            )
        return keep, {"boxes": diagnostics, "kept": int(keep.sum()), "suppressed": int((~keep).sum())}

    @staticmethod
    def _center_inside(box: np.ndarray, whole_boxes: np.ndarray) -> bool:
        center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        return bool(
            np.any(
                (center[0] >= whole_boxes[:, 0])
                & (center[0] <= whole_boxes[:, 2])
                & (center[1] >= whole_boxes[:, 1])
                & (center[1] <= whole_boxes[:, 3])
            )
        )
