"""Target generation and score adjustment for an optional candidate-quality branch."""

from __future__ import annotations

import torch


def candidate_quality_targets(
    class_scores: torch.Tensor, predicted_boxes: torch.Tensor, target_boxes: torch.Tensor, topk: int = 300
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return high-scoring candidate indices and their best IoU to any non-padding ground-truth box."""
    if class_scores.ndim != 3 or predicted_boxes.ndim != 3 or target_boxes.ndim != 3:
        raise ValueError("Expected batched class scores and box tensors")
    if class_scores.shape[:2] != predicted_boxes.shape[:2] or predicted_boxes.shape[0] != target_boxes.shape[0]:
        raise ValueError("Candidate scores and boxes must share batch and anchor dimensions")
    if topk < 1:
        raise ValueError("topk must be positive")

    count = min(topk, predicted_boxes.shape[1])
    candidate_indices = class_scores.detach().amax(-1).topk(count, dim=1).indices
    candidate_boxes = predicted_boxes.detach().gather(1, candidate_indices[..., None].expand(-1, -1, 4))
    targets = torch.zeros(candidate_boxes.shape[:2], dtype=candidate_boxes.dtype, device=candidate_boxes.device)

    for batch_index, boxes in enumerate(target_boxes):
        valid = (boxes[:, 2:] > boxes[:, :2]).all(1)
        boxes = boxes[valid]
        if not boxes.numel():
            continue
        candidates = candidate_boxes[batch_index]
        top_left = torch.maximum(candidates[:, None, :2], boxes[None, :, :2])
        bottom_right = torch.minimum(candidates[:, None, 2:], boxes[None, :, 2:])
        intersection = (bottom_right - top_left).clamp(min=0).prod(-1)
        candidate_area = (candidates[:, 2:] - candidates[:, :2]).clamp(min=0).prod(-1)
        target_area = (boxes[:, 2:] - boxes[:, :2]).clamp(min=0).prod(-1)
        union = candidate_area[:, None] + target_area[None, :] - intersection
        iou = intersection / union.clamp(min=torch.finfo(union.dtype).eps)
        targets[batch_index] = iou.amax(1)

    return candidate_indices, targets


def adjust_candidate_scores(scores: torch.Tensor, quality: torch.Tensor, strength: float) -> torch.Tensor:
    """Blend class confidence with predicted box quality while preserving the original score at strength zero."""
    if not 0 <= strength <= 1:
        raise ValueError("candidate quality strength must be in [0, 1]")
    return scores * ((1 - strength) + strength * quality.clamp(0, 1))
