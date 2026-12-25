"""Audit YOLO test manifests for center heatmap design."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def read_boxes(path, width, height, allow_missing):
    parts = list(path.parts)
    index = max(i for i, name in enumerate(parts) if name == "images")
    parts[index] = "labels"
    label = Path(*parts).with_suffix(".txt")
    if not label.is_file() and allow_missing:
        return np.empty((0, 4)), True
    boxes = []
    for line in label.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        cls, x, y, w, h = map(float, line.split())
        if cls != 0 or not np.isfinite([x, y, w, h]).all() or w <= 0 or h <= 0:
            raise ValueError(f"Invalid label {label}: {line}")
        boxes.append(((x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height))
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    boxes = boxes.clip(0, [width, height, width, height])
    if (boxes[:, 2:] <= boxes[:, :2]).any():
        raise ValueError(f"Degenerate clipped box in {label}")
    return boxes, False


def geometry(boxes, width, height, size):
    wh = boxes[:, 2:] - boxes[:, :2]
    gain = size / max(height, width)
    padding = [(size - round(width * gain)) // 2, (size - round(height * gain)) // 2]
    model_boxes = boxes * gain + np.tile(padding, 2)
    model_wh = wh * gain
    centers = (model_boxes[:, :2] + model_boxes[:, 2:]) / 2
    i, j = np.triu_indices(len(boxes), k=1)
    inter = np.maximum(np.minimum(boxes[i, 2:], boxes[j, 2:]) - np.maximum(boxes[i, :2], boxes[j, :2]), 0).prod(1)
    area = wh.prod(1)
    iou = inter / (area[i] + area[j] - inter)
    distance = np.abs(centers[i] - centers[j]).max(1)
    near = (iou >= 0.10) | (distance <= 16)
    nearby_objects = np.union1d(i[near], j[near]).size
    counts = Counter(
        instances=len(boxes),
        single_frames=int(len(boxes) == 1),
        multi_frames=int(len(boxes) >= 2),
        dense_frames=int(len(boxes) >= 3 or near.any()),
        nearby_objects=nearby_objects,
        pairs=len(i),
        near_pairs=int(near.sum()),
        pairs_iou_ge_07=int((iou >= 0.7).sum()),
        native_small_both=int((wh < 32).all(1).sum()),
        native_small_area=int((area < 1024).sum()),
        input_small_both=int((model_wh < 32).all(1).sum()),
        input_small_area=int((model_wh.prod(1) < 1024).sum()),
        input_short_edge_lt_4=int((model_wh.min(1) < 4).sum()),
    )
    for stride in (4, 8):
        cells = np.floor(centers / stride)
        grid_distance = np.abs(cells[i] - cells[j]).max(1)
        counts[f"near_pairs_same_cell_s{stride}"] = int((near & (grid_distance == 0)).sum())
        counts[f"near_pairs_within_one_cell_s{stride}"] = int((near & (grid_distance <= 1)).sum())
    for low, high in ((0, 4), (4, 8), (8, 16), (16, 32), (32, np.inf)):
        counts[f"pair_distance_{low}_{high}"] = int(((distance >= low) & (distance < high)).sum())
    for low, high in ((0, 8), (8, 16), (16, 32), (32, 64), (64, np.inf)):
        longest = model_wh.max(1)
        counts[f"input_long_side_{low}_{high}"] = int(((longest >= low) & (longest < high)).sum())
    return counts


def contrast(image, boxes):
    # Compute a local box-core/background proxy after excluding every annotated box from the ring.
    scale = min(1, 640 / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    height, width = image.shape[:2]
    lab = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    occupied = np.zeros((height, width), dtype=bool)
    for x1, y1, x2, y2 in boxes * scale:
        occupied[int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))] = True
    deltas = []
    for x1, y1, x2, y2 in boxes * scale:
        w, h = x2 - x1, y2 - y1
        left, top = max(0, int(x1 - w / 4)), max(0, int(y1 - h / 4))
        right, bottom = min(width, int(np.ceil(x2 + w / 4))), min(height, int(np.ceil(y2 + h / 4)))
        ring = lab[top:bottom, left:right][~occupied[top:bottom, left:right]]
        core = lab[int(np.ceil(y1 + h / 4)):int(y2 - h / 4), int(np.ceil(x1 + w / 4)):int(x2 - w / 4)]
        if len(ring) >= 32 and core.shape[0] * core.shape[1] >= 16:
            delta = np.median(core.reshape(-1, 3), axis=0) - np.median(ring, axis=0)
            deltas.append((float(np.linalg.norm(delta)), float(abs(delta[0]))))
    return deltas, int(np.median(gray)), float(np.quantile(np.ptp(image, axis=2), 0.95)) <= 3


def audit_frame(task):
    path, size, allow_missing = task
    with Image.open(path) as source:
        width, height = source.size
        exif = source.getexif()
        has_exif_capture_time = bool(exif.get(36867) or exif.get_ifd(34665).get(36867))
        boxes, label_missing = read_boxes(path, width, height, allow_missing)
        deltas, luma, near_gray = contrast(np.asarray(source.convert("RGB")), boxes)
    counts = geometry(boxes, width, height, size)
    counts.update(frames=1, missing_labels=int(label_missing), near_gray_frames=int(near_gray),
                  luma_lt_40_frames=int(luma < 40), exif_capture_time_frames=int(has_exif_capture_time))
    return path, path.parent.parent.name, counts, deltas, luma


def summary(rows):
    counts = Counter()
    by_scene = defaultdict(list)
    deltas = []
    lumas = []
    for _, scene, frame_counts, contrast_values, luma in rows:
        counts.update(frame_counts)
        by_scene[scene].append((None, scene, frame_counts, contrast_values, luma))
        deltas.extend(contrast_values)
        lumas.append(luma)
    stats = dict(counts)
    stats["luma_median_p10_p50_p90"] = np.quantile(lumas, [0.1, 0.5, 0.9]).tolist()
    stats["contrast_valid_instances"] = len(deltas)
    if deltas:
        de, dl = np.asarray(deltas).T
        stats.update(delta_e76_p10_p50_p90=np.quantile(de, [0.1, 0.5, 0.9]).tolist(),
                     delta_e76_lt_10=int((de < 10).sum()), delta_l_lt_10=int((dl < 10).sum()))
    return stats, by_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", type=Path, nargs="+")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--allow-missing-labels", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.imgsz <= 0 or args.imgsz % 32:
        parser.error("--imgsz must be a positive multiple of 32")
    lists = {}
    for manifest in args.manifests:
        entries = (Path(line.strip()) for line in manifest.read_text(encoding="utf-8-sig").splitlines() if line.strip())
        paths = list(dict.fromkeys((manifest.parent / path).resolve() for path in entries))
        if not paths:
            parser.error(f"Empty manifest: {manifest}")
        lists[str(manifest)] = paths
    paths = list(dict.fromkeys(path for entries in lists.values() for path in entries))
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        rows = {row[0]: row for row in executor.map(
            audit_frame, ((path, args.imgsz, args.allow_missing_labels) for path in paths)
        )}
    output = {"imgsz": args.imgsz, "splits": {}}
    for name, entries in [*lists.items(), ("unique_paths", paths)]:
        counts, groups = summary([rows[path] for path in entries])
        output["splits"][name] = {**counts, "scenes": {scene: summary(group)[0] for scene, group in groups.items()}}
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
