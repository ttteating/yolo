"""Capture native validator outputs and score frozen deer containment ablations without new inference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.metrics import DetMetrics, box_iou
from ultralytics.utils.nms import iomin_suppression


class RecordingValidator(DetectionValidator):
    """Record the exact network-space boxes used by the native AP calculation, without changing metrics."""

    def init_metrics(self, model):
        """Open a fresh per-run prediction stream."""
        super().init_metrics(model)
        self.prediction_path = self.save_dir / "predictions.jsonl"
        if self.prediction_path.exists():
            raise FileExistsError(f"Refusing to overwrite frozen predictions: {self.prediction_path}")

    def update_metrics(self, preds, batch):
        """Append all images, including those with no predictions or no GT."""
        with self.prediction_path.open("a", encoding="utf-8") as stream:
            for index, pred in enumerate(preds):
                gt = self._prepare_batch(index, batch)
                row = {
                    "image": batch["im_file"][index],
                    "coordinate_space": "letterboxed_input_xyxy",
                    "shape": list(batch["img"].shape[2:]),
                    "original_shape": list(gt["ori_shape"]),
                    "pred": torch.cat((pred["bboxes"], pred["conf"][:, None], pred["cls"][:, None]), 1).cpu().tolist(),
                    "gt": torch.cat((gt["bboxes"], gt["cls"][:, None]), 1).cpu().tolist(),
                }
                stream.write(json.dumps(row) + "\n")
        super().update_metrics(preds, batch)


def load_predictions(path):
    """Load a complete frozen prediction stream."""
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def tensors(row):
    """Restore empty-safe CPU tensors from a prediction row."""
    return (
        torch.tensor(row["pred"], dtype=torch.float32).reshape(-1, 6),
        torch.tensor(row["gt"], dtype=torch.float32).reshape(-1, 5),
    )


def suppress(pred, threshold, ratio):
    """Use the same production suppression implementation for cached ablations."""
    return pred[iomin_suppression(pred[:, :4], pred[:, 4], pred[:, 5], threshold, ratio)]


def true_positives(validator, detections, gt):
    """Count one-to-one class-consistent matches at IoU .5."""
    if not len(detections):
        return 0
    return int(
        validator.match_predictions(detections[:, 5], gt[:, 4], box_iou(gt[:, :4], detections[:, :4]))[:, 0].sum()
    )


def duplicate_details(pred):
    """Return fixed-definition duplicate pairs and greedy removable box count at conf>=.25."""
    pred = pred[pred[:, 4] >= 0.25]
    boxes = pred[:, :4]
    areas = (boxes[:, 2:] - boxes[:, :2]).clamp(min=0).prod(1)
    small = torch.minimum(areas[:, None], areas[None])
    large = torch.maximum(areas[:, None], areas[None])
    inter = (
        (torch.minimum(boxes[:, None, 2:], boxes[None, :, 2:]) - torch.maximum(boxes[:, None, :2], boxes[None, :, :2]))
        .clamp(min=0)
        .prod(2)
    )
    pairs = torch.triu(
        (small > 0) & (inter > 0.8 * small) & (small < 0.4 * large) & (pred[:, 5, None] == pred[None, :, 5]), diagonal=1
    )
    return {
        "pairs": int(pairs.sum()),
        "extra_boxes": len(pred) - len(suppress(pred, 0.8, 0.4)),
        "boxes": len(pred),
        "max_conf": float(pred[:, 4].max()) if len(pred) else 0.0,
    }


def score(rows, threshold=None, ratio=None, selected_images=None):
    """Compute native AP, fixed DUP and loss of previously detected GTs in double-target images."""
    validator = DetectionValidator(
        save_dir=Path(__file__).resolve().parents[1] / "runs2/diagnostics/cache_scoring",
        args={"plots": False, "device": "cpu"},
    )
    validator.device = torch.device("cpu")
    metrics = DetMetrics(names={0: "Moschus berezovskii"})
    details = []
    doubles = eligible = killed = 0
    for row in rows:
        if selected_images is not None and row["image"] not in selected_images:
            continue
        original, gt = tensors(row)
        pred = original if threshold is None else suppress(original, threshold, ratio)
        pred_dict = {"bboxes": pred[:, :4], "conf": pred[:, 4], "cls": pred[:, 5]}
        gt_dict = {"bboxes": gt[:, :4], "cls": gt[:, 4]}
        stats = validator._process_batch(pred_dict, gt_dict)
        metrics.update_stats(
            {
                **stats,
                "conf": pred[:, 4].numpy(),
                "pred_cls": pred[:, 5].numpy(),
                "target_cls": gt[:, 4].numpy(),
                "target_img": np.unique(gt[:, 4].numpy()),
                "im_name": row["image"],
            }
        )
        detail = {"image": row["image"], **duplicate_details(pred)}
        if len(gt) == 2:
            doubles += 1
            before = original[original[:, 4] >= 0.25]
            after = pred[pred[:, 4] >= 0.25]
            if true_positives(validator, before, gt) == 2:
                eligible += 1
                if true_positives(validator, after, gt) < 2:
                    killed += 1
        details.append(detail)
    if not details:
        raise ValueError("No matching images in frozen predictions")
    metrics.process(plot=False)
    return {
        "map5095": float(metrics.box.map),
        "map50": float(metrics.box.map50),
        "images": len(details),
        "duplicate_images": sum(row["pairs"] > 0 for row in details),
        "dup_rate": sum(row["pairs"] > 0 for row in details) / len(details),
        "pairs": sum(row["pairs"] for row in details),
        "extra_boxes": sum(row["extra_boxes"] for row in details),
        "double_images": doubles,
        "eligible_double_images": eligible,
        "killed_double_images": killed,
        "kill_rate_all": killed / doubles if doubles else None,
        "kill_rate_eligible": killed / eligible if eligible else None,
        "per_image": details,
    }
