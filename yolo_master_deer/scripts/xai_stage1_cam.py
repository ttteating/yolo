#!/usr/bin/env python3
"""Stage 1: inspect a YOLO-Master model and generate single-image Grad-CAM maps."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from common import ROOT, load_local_ultralytics


def load_model(weights: Path, device: torch.device):
    sys.path.insert(0, str(ROOT / "scripts"))
    load_local_ultralytics()
    from ultralytics import YOLO

    yolo = YOLO(str(weights), task="detect")
    model = yolo.model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return yolo, model


def tensor_output(output):
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            found = tensor_output(item)
            if found is not None:
                return found
    if isinstance(output, dict):
        for item in output.values():
            found = tensor_output(item)
            if found is not None:
                return found
    return None


def inspect_layers(model: torch.nn.Module, imgsz: int, device: torch.device):
    records, handles = [], []

    def hook(index):
        def capture(module, _inputs, output):
            value = tensor_output(output)
            if value is not None and value.ndim == 4:
                records.append({
                    "index": index,
                    "type": type(module).__name__,
                    "shape": list(value.shape),
                    "requires_grad": value.requires_grad,
                })
        return capture

    for index, module in enumerate(model.model):
        handles.append(module.register_forward_hook(hook(index)))
    with torch.no_grad():
        model(torch.zeros(1, 3, imgsz, imgsz, device=device))
    for handle in handles:
        handle.remove()
    return records


def auto_layer_indices(records, imgsz: int, head_index: int):
    selected = []
    for name, divisor in (("P3", 8), ("P4", 16), ("P5", 32)):
        target = imgsz // divisor
        candidates = [r for r in records if r["index"] != head_index and r["shape"][-2:] == [target, target]]
        if not candidates:
            raise ValueError(f"Could not find a P-level feature at {target}x{target}; use --inspect and explicit indices")
        selected.append(candidates[-1]["index"])
    if len(set(selected)) != 3:
        raise ValueError(f"Automatic P3/P4/P5 selection produced duplicate layer indices: {selected}")
    return selected


def letterbox(image: np.ndarray, imgsz: int):
    """Ultralytics-style centered square letterbox and its inverse geometry."""
    height, width = image.shape[:2]
    scale = min(imgsz / height, imgsz / width)
    resized_w, resized_h = int(round(width * scale)), int(round(height * scale))
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = imgsz - resized_w, imgsz - resized_h
    left, top = int(round(pad_w / 2 - 0.1)), int(round(pad_h / 2 - 0.1))
    right, bottom = pad_w - left, pad_h - top
    canvas = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    transform = {"scale": scale, "left": left, "top": top, "resized_w": resized_w, "resized_h": resized_h}
    return canvas, transform


def undo_letterbox(cam: np.ndarray, original_shape, transform):
    height, width = original_shape[:2]
    left, top = transform["left"], transform["top"]
    resized_w, resized_h = transform["resized_w"], transform["resized_h"]
    if cam.shape[0] <= top or cam.shape[1] <= left:
        raise ValueError("CAM map is too small to remove letterbox padding")
    crop = cam[top : top + resized_h, left : left + resized_w]
    if crop.size == 0 or crop.shape[:2] != (resized_h, resized_w):
        raise ValueError("Inverse letterbox crop dimensions do not match resize geometry")
    return cv2.resize(crop, (width, height), interpolation=cv2.INTER_LINEAR)


def find_class_scores(output, class_id: int):
    """Read differentiable class logits from the raw Detect output, before NMS."""
    if not isinstance(output, (tuple, list)) or len(output) < 2:
        raise TypeError(f"Expected eval Detect output (decoded, raw), got {type(output).__name__}")
    raw = output[1]
    if not isinstance(raw, dict):
        raise TypeError(f"Expected raw Detect dictionary, got {type(raw).__name__}")
    if "one2many" in raw:
        raw = raw["one2many"]
    if not isinstance(raw, dict) or "scores" not in raw:
        raise KeyError(f"Could not find raw class scores in Detect output keys: {list(raw) if isinstance(raw, dict) else raw}")
    scores = raw["scores"]
    if scores.ndim != 3:
        raise ValueError(f"Expected raw scores shaped [B, classes, locations], got {tuple(scores.shape)}")
    if not 0 <= class_id < scores.shape[1]:
        raise ValueError(f"class_id={class_id} is outside model class range 0..{scores.shape[1] - 1}")
    return scores[:, class_id, :]


def normalize_cam(cam: torch.Tensor):
    cam = cam.detach().float().squeeze()
    cam = torch.relu(cam)
    minimum, maximum = cam.min(), cam.max()
    if not torch.isfinite(cam).all() or float(maximum - minimum) <= 1e-12:
        raise ValueError("CAM is all-zero, constant, or non-finite; try LayerCAM/Grad-CAM++ or another layer")
    return ((cam - minimum) / (maximum - minimum)).cpu().numpy().astype(np.float32)


def make_cam(activation: torch.Tensor, gradient: torch.Tensor, method: str):
    activation = activation.float()
    gradient = gradient.float()
    if method == "gradcam":
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activation).sum(dim=1, keepdim=True)
    elif method == "gradcam++":
        grad2, grad3 = gradient.pow(2), gradient.pow(3)
        denominator = 2 * grad2 + (activation * grad3).sum(dim=(2, 3), keepdim=True)
        alpha = grad2 / (denominator + 1e-8)
        weights = (alpha * F.relu(gradient)).sum(dim=(2, 3), keepdim=True)
        cam = (weights * activation).sum(dim=1, keepdim=True)
    elif method == "layercam":
        cam = (F.relu(gradient) * activation).sum(dim=1, keepdim=True)
    else:
        raise ValueError(f"Gradient CAM does not implement method {method}")
    return normalize_cam(cam)


def eigen_cam(activation: torch.Tensor):
    """PCA over spatial channel vectors; diagnostic only and does not use target gradients."""
    features = activation.detach().float().squeeze(0).flatten(1).T
    features = features - features.mean(dim=0, keepdim=True)
    _u, _s, vh = torch.linalg.svd(features, full_matrices=False)
    projection = features @ vh[0]
    return normalize_cam(projection.reshape(1, 1, *activation.shape[-2:]))


def to_original(cam: np.ndarray, image_shape, transform):
    network_cam = cv2.resize(cam, (transform["resized_w"] + (transform["left"] * 2),
                                   transform["resized_h"] + (transform["top"] * 2)),
                             interpolation=cv2.INTER_LINEAR)
    # Pad asymmetry can make the previous size one pixel short; place the CAM in the exact network canvas.
    canvas_h = transform["resized_h"] + (transform["top"] * 2)
    canvas_w = transform["resized_w"] + (transform["left"] * 2)
    if network_cam.shape[:2] != (canvas_h, canvas_w):
        network_cam = cv2.resize(cam, (canvas_w, canvas_h), interpolation=cv2.INTER_LINEAR)
    return undo_letterbox(network_cam, image_shape, transform)


def render(image_bgr, cam, overlay_path: Path, heatmap_path: Path, array_path: Path, alpha=0.42):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    color = cv2.applyColorMap(np.uint8(np.clip(cam, 0, 1) * 255), cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(image_rgb, 1 - alpha, color, alpha, 0)
    cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(heatmap_path), cv2.cvtColor(color, cv2.COLOR_RGB2BGR))
    np.save(array_path, cam.astype(np.float32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--class-id", type=int, default=0)
    parser.add_argument("--layer-indices", nargs="+", type=int, default=None,
                        help="Three top-level model layer indices in P3/P4/P5 order; defaults to automatic shape inspection")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="cpu", help="CPU for first run, or CUDA device such as 0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--cam-method", choices=("gradcam", "gradcam++", "layercam", "eigencam"), default="gradcam")
    parser.add_argument("--inspect", action="store_true", help="Print layer indices and feature map sizes, then exit")
    args = parser.parse_args()

    if not args.weights.is_file() or not args.source.is_file():
        parser.error("--weights and --source must point to existing files")
    if args.imgsz < 32 or args.imgsz % 32:
        parser.error("--imgsz must be at least 32 and divisible by 32")
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")
    if args.device == "cpu":
        device = torch.device("cpu")
    else:
        if not torch.cuda.is_available():
            parser.error("CUDA was requested but is unavailable")
        device = torch.device(f"cuda:{args.device}" if args.device.isdigit() else args.device)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(args.output.resolve() / "runtime_config"))
    yolo, model = load_model(args.weights.resolve(), device)
    head_index = len(model.model) - 1
    records = inspect_layers(model, args.imgsz, device)
    print("Top-level feature layers (index, module, BCHW):")
    for record in records:
        print(f"{record['index']:>3} {record['type']:<24} {record['shape']}")
    if args.inspect:
        print("Automatic P3/P4/P5 candidate indices:", auto_layer_indices(records, args.imgsz, head_index))
        return

    layer_indices = args.layer_indices or auto_layer_indices(records, args.imgsz, head_index)
    if len(layer_indices) != 3 or len(set(layer_indices)) != 3:
        parser.error("Specify exactly three distinct --layer-indices in P3 P4 P5 order")
    record_by_index = {record["index"]: record for record in records}
    for index in layer_indices:
        if index not in record_by_index or index == head_index:
            parser.error(f"Layer {index} is not an eligible 4D feature layer")
    if args.cam_method == "eigencam":
        gradient_required = False
    else:
        gradient_required = True

    image_bgr = cv2.imread(str(args.source), cv2.IMREAD_COLOR)
    if image_bgr is None:
        parser.error(f"Could not decode image: {args.source}")
    result = yolo.predict(source=str(args.source), imgsz=args.imgsz, conf=args.conf, device=str(device), verbose=False)[0]
    boxes = result.boxes
    selected = []
    if boxes is not None and len(boxes):
        for index in range(len(boxes)):
            cls = int(boxes.cls[index].item())
            conf = float(boxes.conf[index].item())
            if cls == args.class_id and conf >= args.conf:
                selected.append({"box_xyxy": [float(x) for x in boxes.xyxy[index].tolist()], "confidence": conf})
    if not selected:
        raise SystemExit(f"No class {args.class_id} detection at conf >= {args.conf}; no CAM generated")

    network_bgr, transform = letterbox(image_bgr, args.imgsz)
    network_rgb = cv2.cvtColor(network_bgr, cv2.COLOR_BGR2RGB)
    input_tensor = torch.from_numpy(network_rgb).permute(2, 0, 1).unsqueeze(0).to(device).float().div(255.0)
    input_tensor.requires_grad_(True)
    activations, handles = {}, []
    for index in layer_indices:
        def capture(_module, _inputs, output, layer=index):
            value = tensor_output(output)
            if value is None or value.ndim != 4:
                raise TypeError(f"Selected layer {layer} did not return a BCHW tensor")
            activations[layer] = value
        handles.append(model.model[index].register_forward_hook(capture))
    try:
        # Some Ultralytics utilities wrap inference in inference_mode; enable_grad alone cannot
        # restore autograd inside that context, so explicitly disable it for the CAM forward.
        with torch.inference_mode(False), torch.enable_grad():
            model.zero_grad(set_to_none=True)
            output = model(input_tensor)
            class_scores = find_class_scores(output, args.class_id)
            if gradient_required and not class_scores.requires_grad:
                raw = output[1] if isinstance(output, (tuple, list)) and len(output) > 1 else None
                branch_info = {}
                if isinstance(raw, dict):
                    for branch, values in raw.items():
                        if isinstance(values, dict):
                            branch_info[branch] = {
                                key: (tuple(value.shape), value.requires_grad, value.grad_fn is not None)
                                for key, value in values.items()
                                if torch.is_tensor(value)
                            }
                        elif torch.is_tensor(values):
                            branch_info[branch] = (tuple(values.shape), values.requires_grad, values.grad_fn is not None)
                raise RuntimeError(
                    "Detection class score has no gradient; model output path may be detached. "
                    f"raw branches={branch_info}, grad_enabled={torch.is_grad_enabled()}, "
                    f"inference_mode={torch.is_inference_mode_enabled()}, "
                    f"input_inference={torch.is_inference(input_tensor)}, "
                    f"activation_grad={{{', '.join(f'{i}: {v.requires_grad}' for i, v in activations.items())}}}"
                )
            cams, layer_methods = {}, {}
            for layer, label in zip(layer_indices, ("P3", "P4", "P5")):
                activation = activations.get(layer)
                if activation is None:
                    raise RuntimeError(f"Hook did not capture selected feature layer {layer}")
                if args.cam_method == "eigencam":
                    cam_small = eigen_cam(activation)
                else:
                    # Detect concatenates locations in P3, P4, P5 order. Use this layer's
                    # own class logits so another pyramid scale cannot make its gradient zero.
                    locations = activation.shape[-2] * activation.shape[-1]
                    preceding = sum(
                        activations[previous].shape[-2] * activations[previous].shape[-1]
                        for previous in layer_indices[:layer_indices.index(layer)]
                    )
                    target_score = class_scores[:, preceding : preceding + locations].max()
                    if target_score.numel() != 1:
                        raise RuntimeError(f"Could not map {label} feature map to Detect locations")
                    gradient = torch.autograd.grad(target_score, activation, retain_graph=True, allow_unused=True)[0]
                    if gradient is None:
                        raise RuntimeError(f"No gradient reached layer {layer}; choose a later feature layer")
                    try:
                        cam_small = make_cam(activation, gradient, args.cam_method)
                        layer_methods[label] = args.cam_method
                    except ValueError as exc:
                        if "all-zero" not in str(exc) or args.cam_method == "layercam":
                            raise
                        cam_small = make_cam(activation, gradient, "layercam")
                        layer_methods[label] = "layercam (fallback: requested CAM was all-zero)"
                        print(f"WARNING: {label} {args.cam_method} was all-zero; using LayerCAM for this scale")
                cam_network = F.interpolate(
                    torch.from_numpy(cam_small)[None, None].to(device),
                    size=(args.imgsz, args.imgsz), mode="bilinear", align_corners=False,
                )[0, 0].cpu().numpy()
                cams[label] = undo_letterbox(cam_network, image_bgr.shape, transform)
    finally:
        for handle in handles:
            handle.remove()

    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / "original.png"), image_bgr)
    for label, cam in cams.items():
        render(image_bgr, cam, output_dir / f"{label.lower()}_overlay.png",
               output_dir / f"{label.lower()}_heatmap.png", output_dir / f"{label.lower()}_cam.npy")
    figure, axes = plt.subplots(1, 4, figsize=(18, 5), constrained_layout=True)
    axes[0].imshow(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original")
    for axis, label in zip(axes[1:], ("P3", "P4", "P5")):
        axis.imshow(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        axis.imshow(cams[label], cmap="jet", alpha=0.45, vmin=0, vmax=1)
        axis.set_title(f"{label} {layer_methods.get(label, args.cam_method)}")
    for axis in axes:
        axis.axis("off")
    figure.savefig(output_dir / "comparison_p3_p4_p5.png", dpi=160)
    plt.close(figure)
    metadata = {
        "weights": str(args.weights.resolve()),
        "source": str(args.source.resolve()),
        "class_id": args.class_id,
        "selected_detections": selected,
        "target_definition": "maximum raw one-to-many Detect class logit within each selected pyramid scale",
        "cam_method": args.cam_method,
        "layer_methods": layer_methods,
        "layer_indices_p3_p4_p5": layer_indices,
        "layer_shapes": {label: record_by_index[index]["shape"] for index, label in zip(layer_indices, ("P3", "P4", "P5"))},
        "imgsz": args.imgsz,
        "letterbox": transform,
        "inverse_letterbox_checked": True,
        "device": str(device),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output_dir), "detections": len(selected), "layers": layer_indices,
                      "artifacts": ["original.png", "p3_overlay.png", "p4_overlay.png", "p5_overlay.png",
                                    "p3_heatmap.png", "p4_heatmap.png", "p5_heatmap.png",
                                    "p3_cam.npy", "p4_cam.npy", "p5_cam.npy", "comparison_p3_p4_p5.png",
                                    "metadata.json"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
