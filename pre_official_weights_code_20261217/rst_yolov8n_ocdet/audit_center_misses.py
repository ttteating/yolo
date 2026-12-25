"""Trace RST box coverage before confidence filtering and after NMS."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from rst_yolov8n_ocdet import install_center_detect
from rst_yolov8n_ocdet.audit_center_scene import read_boxes

install_center_detect()

from ultralytics.data.augment import LetterBox
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import xywh2xyxy


def coverage(ious, scores, threshold):
    eligible = (ious >= 0.5) & (scores > threshold)
    columns = eligible.any(0)
    eligible, ious = eligible[:, columns], ious[:, columns]
    valid = np.where(eligible, len(ious) + 1 + ious, 0)
    rows, cols = linear_sum_assignment(valid, maximize=True)
    matched = np.zeros(len(eligible), dtype=bool)
    matched[rows] = eligible[rows, cols]
    return int(matched.sum())


def update_counts(counts, iou, scores, suppressed, mask, conf):
    counts["frames"] += 1
    counts["instances"] += int(mask.sum())
    counts["covered_raw"] += coverage(iou[mask], scores, -np.inf)
    counts["covered_conf_005"] += coverage(iou[mask], scores, 0.05)
    counts["covered_before_nms"] += coverage(iou[mask], scores, conf)
    counts["covered_after_nms"] += coverage(iou[mask][:, suppressed], scores[suppressed], conf)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--imgsz", default=960, type=int)
    parser.add_argument("--conf", default=0.25, type=float)
    args = parser.parse_args()
    install_local_ultralytics()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    model, _ = load_checkpoint(args.weights, device=device)
    model = model.eval()
    letterbox = LetterBox((args.imgsz, args.imgsz))
    groups = defaultdict(Counter)
    paths = dict.fromkeys(filter(None, args.manifest.read_text(encoding="utf-8-sig").splitlines()))
    for entry in paths:
        path = (args.manifest.parent / entry).resolve()
        with Image.open(path) as source:
            width, height = source.size
            gt = read_boxes(path, width, height, False)[0]
            image = letterbox(image=np.asarray(source.convert("RGB")))
        gain = args.imgsz / max(width, height)
        padding = np.tile([(args.imgsz - round(width * gain)) // 2, (args.imgsz - round(height * gain)) // 2], 2)
        gt = gt * gain + padding
        rgb = torch.from_numpy(image.transpose(2, 0, 1).copy()).to(device).float()[None] / 255
        decoded = model(rgb)[0]
        _, keep = non_max_suppression(decoded.clone(), args.conf, 0.7, nc=1, return_idxs=True)
        iou = box_iou(torch.tensor(gt, device=device, dtype=torch.float32), xywh2xyxy(decoded[0, :4].T)).cpu().numpy()
        scores = decoded[0, 4].cpu().numpy()
        kept = keep[0].cpu().numpy().reshape(-1).astype(int)
        all_objects = np.ones(len(gt), dtype=bool)
        update_counts(groups["all"], iou, scores, kept, all_objects, args.conf)
        if len(gt) == 1:
            update_counts(groups["single"], iou, scores, kept, all_objects, args.conf)
        if len(gt) >= 2:
            centers = (gt[:, :2] + gt[:, 2:]) / 2
            distance = np.abs(centers[:, None] - centers).max(-1)
            overlaps = box_iou(torch.tensor(gt), torch.tensor(gt)).numpy()
            adjacent = (distance <= 16) | (overlaps >= 0.10)
            np.fill_diagonal(adjacent, False)
            if adjacent.any():
                update_counts(groups["adjacent"], iou, scores, kept, adjacent.any(1), args.conf)
            if len(gt) >= 3 or adjacent.any():
                update_counts(groups["dense"], iou, scores, kept, all_objects, args.conf)
    output = dict(manifest=str(args.manifest), weights=str(args.weights), imgsz=args.imgsz, conf=args.conf,
                  nms_iou=0.7, matching_iou=0.5, groups=groups)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
