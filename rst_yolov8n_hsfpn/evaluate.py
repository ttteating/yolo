"""Evaluate a YOLOv8n RST-HS-FPN model and summarize detection errors."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from rst_yolov8n_hsfpn.train import install_modules

install_modules()

from ultralytics.models.yolo.detect.val import DetectionValidator  # noqa: E402
from ultralytics.utils import nms, ops  # noqa: E402
from ultralytics.utils.metrics import box_iou  # noqa: E402


def _match(boxes: torch.Tensor, scores: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> dict[int, int]:
    if not boxes.numel() or not targets.numel():
        return {}
    overlaps = box_iou(boxes.float(), targets.float()).cpu().numpy()
    order = scores.argsort(descending=True).cpu().tolist()
    assigned_targets = set()
    matches = {}
    for prediction_index in order:
        target_index = int(overlaps[prediction_index].argmax())
        if overlaps[prediction_index, target_index] >= threshold and target_index not in assigned_targets:
            matches[prediction_index] = target_index
            assigned_targets.add(target_index)
    return matches


def _near_pairs(targets: torch.Tensor) -> list[tuple[int, int]]:
    pairs = []
    centers = (targets[:, :2] + targets[:, 2:]) / 2
    sizes = (targets[:, 2:] - targets[:, :2]).clamp(min=0)
    diagonals = sizes.square().sum(1).sqrt()
    for first in range(len(targets)):
        for second in range(first + 1, len(targets)):
            overlap = box_iou(targets[first : first + 1], targets[second : second + 1]).item() > 0
            close = torch.dist(centers[first], centers[second]).item() <= 0.5 * (diagonals[first] + diagonals[second]) / 2
            if overlap or close:
                pairs.append((first, second))
    return pairs


def _image_diagnostics(
    image_name: str,
    ground_truth: torch.Tensor,
    post_nms: torch.Tensor,
    pre_nms: torch.Tensor,
    image_shape: tuple[int, int],
    confidence: float,
) -> dict:
    post_nms = post_nms[post_nms[:, 4] >= confidence]
    pre_nms = pre_nms[pre_nms[:, 4] >= confidence]
    pred_boxes, pred_scores = post_nms[:, :4], post_nms[:, 4]
    pred_matches = _match(pred_boxes, pred_scores, ground_truth)
    pre_matches = _match(pre_nms[:, :4], pre_nms[:, 4], ground_truth)

    area_ratios = []
    edge_errors = []
    gt_coverage = []
    for prediction_index, target_index in pred_matches.items():
        prediction = pred_boxes[prediction_index]
        target = ground_truth[target_index]
        pred_area = ((prediction[2:] - prediction[:2]).clamp(min=0)).prod().item()
        target_area = ((target[2:] - target[:2]).clamp(min=0)).prod().item()
        area_ratios.append(pred_area / max(target_area, 1e-9))
        intersection = (
            (torch.minimum(prediction[2:], target[2:]) - torch.maximum(prediction[:2], target[:2]))
            .clamp(min=0)
            .prod()
            .item()
        )
        gt_coverage.append(intersection / max(target_area, 1e-9))
        scale = torch.tensor([image_shape[1], image_shape[0], image_shape[1], image_shape[0]], device=target.device)
        edge_errors.append(((prediction - target).abs() / scale).tolist())

    post_matched_targets = set(pred_matches.values())
    duplicate_count = 0
    if ground_truth.numel() and pred_boxes.numel():
        overlaps = box_iou(pred_boxes.float(), ground_truth.float())
        for prediction_index in range(len(pred_boxes)):
            if prediction_index in pred_matches:
                continue
            matched_target_indices = list(post_matched_targets)
            if matched_target_indices and (overlaps[prediction_index, matched_target_indices] >= 0.5).any():
                duplicate_count += 1

    pairs = _near_pairs(ground_truth)
    pre_matched_targets = set(pre_matches.values())
    post_pair_hits = sum(first in post_matched_targets and second in post_matched_targets for first, second in pairs)
    pre_pair_hits = sum(first in pre_matched_targets and second in pre_matched_targets for first, second in pairs)
    nms_lost_pairs = sum(
        first in pre_matched_targets
        and second in pre_matched_targets
        and not (first in post_matched_targets and second in post_matched_targets)
        for first, second in pairs
    )
    merged_boxes = 0
    if len(pairs) and pred_boxes.numel():
        overlaps = box_iou(pred_boxes.float(), ground_truth.float())
        for first, second in pairs:
            merged_boxes += int(((overlaps[:, first] >= 0.3) & (overlaps[:, second] >= 0.3)).sum().item())

    return {
        "image": image_name,
        "ground_truths": len(ground_truth),
        "predictions": len(pred_boxes),
        "matched_ground_truths": len(post_matched_targets),
        "near_pairs": len(pairs),
        "near_pairs_detected": int(post_pair_hits),
        "near_pairs_with_pre_nms_candidates": int(pre_pair_hits),
        "near_pairs_lost_after_nms": int(nms_lost_pairs),
        "duplicate_predictions": duplicate_count,
        "cross_target_boxes": merged_boxes,
        "area_ratios": area_ratios,
        "gt_coverage": gt_coverage,
        "edge_errors_normalized": edge_errors,
    }


class DiagnosticsValidator(DetectionValidator):
    """Run native detection metrics and collect matched-instance diagnostics."""

    last_diagnostics: list[dict] = []
    diagnostic_conf = 0.25

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.diagnostics = []
        self.pre_nms_predictions = []

    def postprocess(self, predictions: torch.Tensor) -> list[dict[str, torch.Tensor]]:
        candidates = nms.non_max_suppression(
            predictions,
            conf_thres=self.args.conf,
            iou_thres=1.0,
            multi_label=True,
            max_det=30000,
            max_time_img=1.0,
            nc=self.nc,
            end2end=self.end2end,
        )
        self.pre_nms_predictions = candidates
        return super().postprocess(predictions)

    def update_metrics(self, predictions: list[dict[str, torch.Tensor]], batch: dict) -> None:
        for index, prediction in enumerate(predictions):
            prepared = self._prepare_batch(index, batch)
            ground_truth = ops.xywh2xyxy(prepared["bboxes"])
            image_shape = tuple(batch["img"].shape[2:])
            candidates = self.pre_nms_predictions[index]
            self.diagnostics.append(
                _image_diagnostics(
                    Path(prepared["im_file"]).name,
                    ground_truth,
                    torch.cat((prediction["bboxes"], prediction["conf"][:, None], prediction["cls"][:, None]), dim=1),
                    candidates,
                    image_shape,
                    self.diagnostic_conf,
                )
            )
        super().update_metrics(predictions, batch)

    def get_stats(self) -> dict:
        DiagnosticsValidator.last_diagnostics = self.diagnostics
        return super().get_stats()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--diagnostic-conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    args = parser.parse_args()
    if not args.weights.is_file() or not args.data.is_file():
        raise FileNotFoundError(f"Missing weights or dataset YAML: {args.weights}, {args.data}")
    if not 0 <= args.diagnostic_conf <= 1:
        raise ValueError("diagnostic confidence must be in [0, 1]")

    from ultralytics import YOLO

    DiagnosticsValidator.diagnostic_conf = args.diagnostic_conf
    model = YOLO(str(args.weights), task="detect")
    started = time.perf_counter()
    metrics = model.val(
        validator=DiagnosticsValidator,
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=0,
        conf=args.conf,
        iou=args.iou,
        plots=True,
    )
    validation_seconds = time.perf_counter() - started
    records = DiagnosticsValidator.last_diagnostics
    area_ratios = [value for record in records for value in record["area_ratios"]]
    gt_coverage = [value for record in records for value in record["gt_coverage"]]
    edge_errors = [value for record in records for value in record["edge_errors_normalized"]]
    near_pairs = sum(record["near_pairs"] for record in records)
    summary = {
        "weights": str(args.weights.resolve()),
        "data": str(args.data.resolve()),
        "split": args.split,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "diagnostic_conf": args.diagnostic_conf,
        "iou": args.iou,
        "mAP50_95": float(metrics.box.map),
        "mAP50": float(metrics.box.map50),
        "mAP75": float(metrics.box.map75),
        "mAP90": float(np.asarray(metrics.box.all_ap)[:, 8].mean()),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "matched_area_ratio_mean": float(np.mean(area_ratios)) if area_ratios else None,
        "matched_area_ratio_median": float(np.median(area_ratios)) if area_ratios else None,
        "normalized_edge_error_mean": np.mean(edge_errors, axis=0).tolist() if edge_errors else None,
        "matched_gt_coverage_mean": float(np.mean(gt_coverage)) if gt_coverage else None,
        "duplicate_predictions_per_100_ground_truths": 100
        * sum(record["duplicate_predictions"] for record in records)
        / max(sum(record["ground_truths"] for record in records), 1),
        "near_pair_detection_rate": sum(record["near_pairs_detected"] for record in records) / max(near_pairs, 1),
        "near_pairs_with_pre_nms_candidates": sum(
            record["near_pairs_with_pre_nms_candidates"] for record in records
        ),
        "near_pairs_lost_after_nms": sum(record["near_pairs_lost_after_nms"] for record in records),
        "near_pairs": near_pairs,
        "cross_target_boxes": sum(record["cross_target_boxes"] for record in records),
        "images": len(records),
        "validation_seconds": validation_seconds,
        "per_image": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "per_image"}, indent=2))


if __name__ == "__main__":
    main()
