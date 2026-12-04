#!/usr/bin/env python3
"""Batch CAM generation and background-response metrics for YOLO-Master checkpoints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from common import ROOT
from xai_stage1_cam import eigen_cam, find_class_scores, letterbox, load_model, make_cam, tensor_output, undo_letterbox

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SCENE_ALIASES = {
    "白天室内": "day_indoor", "白天室外": "day_outdoor",
    "夜间室内": "night_indoor", "夜间室外": "night_outdoor",
    "day_indoor": "day_indoor", "day_outdoor": "day_outdoor",
    "night_indoor": "night_indoor", "night_outdoor": "night_outdoor",
}
LAYER_NAMES = {18: "P3", 21: "P4", 24: "P5"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scene_for(path: Path) -> str:
    for part in path.parts:
        if part in SCENE_ALIASES:
            return SCENE_ALIASES[part]
    return "unknown"


def read_sources(source: Path) -> list[Path]:
    if source.is_file() and source.suffix.lower() == ".txt":
        paths = [Path(line.strip().strip('"')) for line in source.read_text(encoding="utf-8-sig").splitlines()]
        return [path for path in paths if str(path).strip()]
    if source.is_file() and source.suffix.lower() in IMAGE_SUFFIXES:
        return [source]
    if source.is_dir():
        return sorted(path for path in source.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
    raise FileNotFoundError(f"--source must be an image, image directory, or UTF-8 test.txt: {source}")


def infer_split_seed(weights: Path) -> int:
    import re
    match = re.search(r"split(42|88|123)", weights.as_posix())
    if not match:
        raise ValueError(f"Could not infer split seed 42/88/123 from checkpoint path: {weights}")
    return int(match.group(1))


def default_source(weights: Path) -> Path:
    seed = infer_split_seed(weights)
    return ROOT / "runs3" / "test_v4_local_evaluation" / "rebased" / f"seed_{seed}" / "test.txt"


def decoded_xyxy(decoded: torch.Tensor) -> torch.Tensor:
    xy, wh = decoded[:, :2], decoded[:, 2:4]
    return torch.cat((xy - wh / 2, xy + wh / 2), dim=1)


def detection_location(output, detection_xyxy, transform, start: int, end: int) -> tuple[int, float]:
    """Match a post-NMS box to the highest-IoU decoded location at the selected scale."""
    if not isinstance(output, (tuple, list)) or not torch.is_tensor(output[0]):
        raise TypeError("Expected decoded Detect output at output[0]")
    decoded = decoded_xyxy(output[0][0, :4].T)[start:end]
    box = torch.tensor(detection_xyxy, dtype=decoded.dtype, device=decoded.device)
    scale, left, top = transform["scale"], transform["left"], transform["top"]
    box[[0, 2]] = box[[0, 2]] * scale + left
    box[[1, 3]] = box[[1, 3]] * scale + top
    x1, y1 = torch.maximum(decoded[:, 0], box[0]), torch.maximum(decoded[:, 1], box[1])
    x2, y2 = torch.minimum(decoded[:, 2], box[2]), torch.minimum(decoded[:, 3], box[3])
    intersection = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area_a = (decoded[:, 2] - decoded[:, 0]).clamp(min=0) * (decoded[:, 3] - decoded[:, 1]).clamp(min=0)
    area_b = (box[2] - box[0]).clamp(min=0) * (box[3] - box[1]).clamp(min=0)
    iou = intersection / (area_a + area_b - intersection + 1e-9)
    index = int(iou.argmax().item()) + start
    return index, float(iou[index - start].item())


def score_bounds(layer: int, activations: dict, head_sources: list[int]):
    """Use the Detect head's source order to map a feature to its raw score segment."""
    if layer not in head_sources:
        raise ValueError(f"Layer {layer} is not a direct input to the Detect head: {head_sources}")
    offset = 0
    for source in head_sources:
        if source == layer:
            activation = activations[layer]
            count = activation.shape[-2] * activation.shape[-1]
            return offset, offset + count
        if source not in activations:
            raise RuntimeError(f"Detect source layer {source} was not captured")
        offset += activations[source].shape[-2] * activations[source].shape[-1]
    raise AssertionError("Unreachable Detect score mapping")


def per_object_metrics(cam: np.ndarray, box, other_boxes: list[list[float]], threshold: float):
    height, width = cam.shape
    x1, y1, x2, y2 = box
    x1, y1 = int(np.clip(np.floor(x1), 0, width - 1)), int(np.clip(np.floor(y1), 0, height - 1))
    x2, y2 = int(np.clip(np.ceil(x2), x1 + 1, width)), int(np.clip(np.ceil(y2), y1 + 1, height))
    object_mask = np.zeros((height, width), dtype=bool)
    object_mask[y1:y2, x1:x2] = True
    excluded = np.zeros((height, width), dtype=bool)
    for other in other_boxes:
        ox1, oy1, ox2, oy2 = other
        ox1, oy1 = int(np.clip(np.floor(ox1), 0, width - 1)), int(np.clip(np.floor(oy1), 0, height - 1))
        ox2, oy2 = int(np.clip(np.ceil(ox2), ox1 + 1, width)), int(np.clip(np.ceil(oy2), oy1 + 1, height))
        excluded[oy1:oy2, ox1:ox2] = True
    background_mask = ~object_mask & ~excluded
    if not object_mask.any() or not background_mask.any():
        raise ValueError("Object or valid background mask is empty after clipping")
    high = cam >= threshold
    high_count = int(high.sum())
    high_in = int((high & object_mask).sum())
    high_out = int((high & background_mask).sum())
    inside_mean, outside_mean = float(cam[object_mask].mean()), float(cam[background_mask].mean())
    return {
        "cam_in_mean": inside_mean,
        "cam_out_mean": outside_mean,
        "ratio_in_out": inside_mean / max(outside_mean, 1e-12),
        "high_resp_in_ratio": high_in / max(high_count, 1),
        "high_resp_out_ratio": high_out / max(high_count, 1),
        "object_high_area_fraction": high_in / max(int(object_mask.sum()), 1),
    }


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict], output: Path):
    groups = defaultdict(list)
    for row in rows:
        groups[row["scene"]].append(row)
    metrics = ("ratio_in_out", "high_resp_out_ratio", "high_resp_in_ratio", "object_high_area_fraction")
    summary = []
    for scene, group in sorted(groups.items()):
        item = {"scene": scene, "detections": len(group), "images": len({r["image_path"] for r in group})}
        for metric in metrics:
            values = np.asarray([float(row[metric]) for row in group], dtype=np.float64)
            item.update({
                f"{metric}_mean": float(values.mean()),
                f"{metric}_median": float(np.median(values)),
                f"{metric}_q25": float(np.quantile(values, 0.25)),
                f"{metric}_q75": float(np.quantile(values, 0.75)),
            })
        summary.append(item)
    write_csv(output / "summary_by_scene.csv", summary)
    (output / "summary_by_scene.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_one(weights: Path, source: Path, args, device):
    model_name = weights.parent.parent.name
    output = (args.output / model_name).resolve()
    output.mkdir(parents=True, exist_ok=True)
    image_paths = read_sources(source)
    if args.max_images is not None:
        image_paths = image_paths[:args.max_images]
    if not image_paths:
        raise ValueError(f"No images found: {source}")
    os.environ.setdefault("YOLO_CONFIG_DIR", str((args.output / "runtime_config").resolve()))
    yolo, model = load_model(weights.resolve(), device)
    records, failures = [], []
    no_detection = 0
    layers = args.layer_indices
    head_sources = model.model[-1].f
    if isinstance(head_sources, int):
        head_sources = [head_sources]
    hook_indices = sorted(set(layers).union(head_sources))

    for number, image_path in enumerate(image_paths, 1):
        scene = scene_for(image_path)
        try:
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Image decode failed")
            result = yolo.predict(source=str(image_path), imgsz=args.imgsz, conf=args.conf,
                                  device=str(device), verbose=False)[0]
            selected = []
            if result.boxes is not None:
                for index in range(len(result.boxes)):
                    if int(result.boxes.cls[index].item()) == args.class_id:
                        selected.append({
                            "box": [float(v) for v in result.boxes.xyxy[index].tolist()],
                            "confidence": float(result.boxes.conf[index].item()),
                        })
            if not selected:
                no_detection += 1
                failures.append({"image_path": str(image_path), "scene": scene, "error": "no_detection"})
                continue

            net_bgr, transform = letterbox(image, args.imgsz)
            net_rgb = cv2.cvtColor(net_bgr, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(net_rgb).permute(2, 0, 1).unsqueeze(0).to(device).float().div(255.0)
            tensor.requires_grad_(args.cam_method != "eigencam")
            activations, handles = {}, []
            for layer in hook_indices:
                if layer < 0 or layer >= len(model.model) - 1:
                    raise ValueError(f"Ineligible feature layer index: {layer}")

                def capture(_module, _inputs, output_value, layer_id=layer):
                    value = tensor_output(output_value)
                    if value is None or value.ndim != 4:
                        raise TypeError(f"Layer {layer_id} did not return BCHW activation")
                    activations[layer_id] = value

                handles.append(model.model[layer].register_forward_hook(capture))
            try:
                with torch.inference_mode(False), torch.enable_grad():
                    model.zero_grad(set_to_none=True)
                    raw_output = model(tensor)
                    scores = find_class_scores(raw_output, args.class_id)
                    maps = {}
                    for layer in layers:
                        activation = activations[layer]
                        start, end = score_bounds(layer, activations, head_sources)
                        if end > scores.shape[-1]:
                            raise ValueError(f"Layer {layer} exceeds Detect score locations")
                        maps[layer] = []
                        matches = [
                            detection_location(raw_output, detection["box"], transform, start, end)
                            for detection in selected
                        ]
                        if args.cam_method == "eigencam":
                            small, actual_method = eigen_cam(activation), "eigencam"
                        else:
                            matched_locations = sorted({index for index, _iou in matches})
                            target = scores[0, matched_locations].sum()
                            if not target.requires_grad:
                                raise RuntimeError("Matched Detect class score is detached")
                            gradient = torch.autograd.grad(target, activation, retain_graph=True, allow_unused=True)[0]
                            if gradient is None:
                                raise RuntimeError(f"No gradient reached layer {layer}")
                            try:
                                small = make_cam(activation, gradient, args.cam_method)
                                actual_method = args.cam_method
                            except ValueError as exc:
                                if "all-zero" not in str(exc) or args.cam_method == "layercam":
                                    raise
                                small = make_cam(activation, gradient, "layercam")
                                actual_method = "layercam_fallback"
                        full = F.interpolate(
                            torch.from_numpy(small)[None, None].to(device),
                            size=(args.imgsz, args.imgsz), mode="bilinear", align_corners=False,
                        )[0, 0].detach().cpu().numpy()
                        original_cam = undo_letterbox(full, image.shape, transform)
                        if not np.isfinite(original_cam).all() or float(original_cam.max() - original_cam.min()) <= 1e-12:
                            raise ValueError(f"CAM became all-zero after inverse letterbox for layer {layer}")
                        for matched, match_iou in matches:
                            maps[layer].append((original_cam, matched, match_iou, actual_method))
            finally:
                for handle in handles:
                    handle.remove()

            all_boxes = [d["box"] for d in selected]
            for layer in layers:
                label = LAYER_NAMES.get(layer, f"layer_{layer}")
                fused_cam, _matched, _match_iou, actual_method = maps[layer][0]
                color = cv2.applyColorMap(np.uint8(np.clip(fused_cam, 0, 1) * 255), cv2.COLORMAP_JET)
                overlay = cv2.addWeighted(image, 1 - args.alpha, color, args.alpha, 0)
                for detection in selected:
                    x1, y1, x2, y2 = [int(round(v)) for v in detection["box"]]
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), 2)
                short_hash = hashlib.sha1(str(image_path).encode("utf-8", errors="replace")).hexdigest()[:8]
                image_dir = output / "visualizations" / scene / f"{image_path.stem}_{short_hash}"
                image_dir.mkdir(parents=True, exist_ok=True)
                overlay_path = image_dir / f"{label.lower()}_overlay.png"
                heat_path = image_dir / f"{label.lower()}_heatmap.png"
                if not cv2.imwrite(str(overlay_path), overlay) or not cv2.imwrite(str(heat_path), color):
                    raise OSError(f"Failed writing CAM images for {image_path}")
                for det_idx, (detection, (cam, matched, match_iou, actual_method)) in enumerate(zip(selected, maps[layer]), 1):
                    metrics = per_object_metrics(
                        cam, detection["box"], [b for i, b in enumerate(all_boxes) if i != det_idx - 1],
                        args.high_threshold,
                    )
                    records.append({
                        "image_path": str(image_path), "model_name": model_name, "scene": scene,
                        "detection_index": det_idx, "class_id": args.class_id, "confidence": detection["confidence"],
                        "detection_box": json.dumps(detection["box"]), "cam_layer": label, "layer_index": layer,
                        "cam_method": actual_method, **metrics, "high_threshold": args.high_threshold,
                        "matched_location": matched, "matched_iou": match_iou,
                        "overlay_path": str(overlay_path.relative_to(output)),
                        "heatmap_path": str(heat_path.relative_to(output)),
                    })
        except Exception as exc:
            failures.append({"image_path": str(image_path), "scene": scene, "error": f"{type(exc).__name__}: {exc}"})
        if number % 10 == 0 or number == len(image_paths):
            print(f"[{model_name}] {number}/{len(image_paths)} images, {len(records)} object CAM rows")

    write_csv(output / "background_bias_metrics.csv", records)
    summarize(records, output)
    (output / "failures.json").write_text(json.dumps(failures, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    run_info = {
        "model_name": model_name, "weights": str(weights.resolve()), "weights_sha256": sha256(weights),
        "source": str(source.resolve()), "source_image_count": len(image_paths),
        "images_with_no_detection": no_detection, "object_cam_count": len(records), "failed_images": len(failures),
        "class_id": args.class_id, "conf": args.conf, "layer_indices": layers, "cam_method": args.cam_method,
        "device": str(device), "imgsz": args.imgsz, "alpha": args.alpha,
        "high_response_threshold": args.high_threshold,
        "high_response_definition": "normalized CAM >= threshold; in/out fractions divide high pixels by all high pixels",
        "background_mask": "outside current box and excluding all other predicted object boxes",
                        "target_matching": "highest-IoU decoded Detect grid location at selected scale; matched logits are summed for a fused CAM",
    }
    (output / "run_summary.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    typical = output / "typical"
    typical.mkdir(exist_ok=True)
    ordered = sorted(records, key=lambda row: float(row["ratio_in_out"]))
    picks = [("low_ratio", r) for r in ordered[:5]] + [("high_ratio", r) for r in ordered[-5:]]
    for category, row in picks:
        source_overlay = output / row["overlay_path"]
        if source_overlay.is_file():
            shutil.copy2(source_overlay, typical / f"{category}_{source_overlay.parent.name}_{source_overlay.name}")
    print(f"Completed {model_name}: {len(records)} CAM rows, {len(failures)} failed images -> {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--weights", type=Path)
    choice.add_argument("--all-models", action="store_true", help="Run all checkpoints under --weights-dir")
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "runs3" / "runs3_compare")
    parser.add_argument("--source", type=Path, default=None, help="test.txt, image, or image directory; auto-select matching split test list by default")
    parser.add_argument("--output", type=Path, default=ROOT / "runs3" / "xai_stage2")
    parser.add_argument("--class-id", type=int, default=0)
    parser.add_argument("--layer-indices", nargs="+", type=int, default=[21], help="Default 21 is P4")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--cam-method", choices=("gradcam", "gradcam++", "layercam", "eigencam"), default="gradcam")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--high-threshold", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.42)
    args = parser.parse_args()
    if args.max_images is not None and args.max_images <= 0:
        parser.error("--max-images must be positive")
    if not 0 <= args.conf <= 1 or not 0 < args.high_threshold <= 1:
        parser.error("--conf must be in [0,1] and --high-threshold in (0,1]")
    if args.device == "cpu":
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device(f"cuda:{args.device}" if args.device.isdigit() else args.device)
    else:
        parser.error("CUDA requested but unavailable")
    if args.all_models:
        checkpoints = sorted(args.weights_dir.glob("*/weights/best.pt"))
        if len(checkpoints) != 6:
            parser.error(f"Expected exactly 6 best.pt files in {args.weights_dir}; found {len(checkpoints)}")
    else:
        checkpoints = [args.weights]
        if not checkpoints[0].is_file():
            parser.error(f"Checkpoint does not exist: {checkpoints[0]}")
    for weights in checkpoints:
        source = args.source if args.source is not None else default_source(weights)
        if not source.exists():
            parser.error(f"Input source does not exist: {source}")
        run_one(weights, source, args, device)


if __name__ == "__main__":
    main()
