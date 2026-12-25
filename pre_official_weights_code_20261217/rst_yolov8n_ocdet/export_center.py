"""Remove the training-only center head from a YOLOv8n+RST checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from rst_yolov8n_ocdet import install_center_detect


install_center_detect()


def strip_center_head(source_path: Path, output_path: Path):
    """Copy all detector tensors into the native RST graph and save a clean checkpoint."""
    from ultralytics.nn.tasks import DetectionModel, load_checkpoint

    source, checkpoint = load_checkpoint(str(source_path), device="cpu")
    if not isinstance(source, DetectionModel) or len(source.model) != 25:
        raise ValueError("Expected a 25-layer YOLOv8n+RST center-supervised checkpoint")
    center_head = source.model[-1]
    if not hasattr(center_head, "center_stride"):
        raise ValueError("The checkpoint has no registered center heatmap head")

    target = DetectionModel(str(HERE / "yolov8n-rst.yaml"), nc=source.nc, verbose=False)
    target_state = target.state_dict()
    source_state = source.float().state_dict()
    detector_state = {
        key: value for key, value in source_state.items()
        if not key.startswith("model.24.center_") and key != "_mixture_loss_ema_buf"
    }
    missing, unexpected = target.load_state_dict(detector_state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Native RST state transfer failed: missing={missing}, unexpected={unexpected}")
    target.names = source.names
    target.args = getattr(source, "args", {})
    target.task = "detect"
    target.pt_path = str(output_path)
    if target_state.keys() != target.state_dict().keys():
        raise RuntimeError("The exported detector state structure changed unexpectedly")

    source.eval()
    target.eval()
    with torch.inference_mode():
        image = torch.zeros(1, 3, 256, 256)
        source_output = source(image)
        target_output = target(image)
        source_prediction = source_output[0] if isinstance(source_output, tuple) else source_output
        target_prediction = target_output[0] if isinstance(target_output, tuple) else target_output
        if not torch.allclose(source_prediction, target_prediction, rtol=1e-6, atol=1e-6):
            raise RuntimeError("The stripped RST model changed detector predictions")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint["model"] = target.float().cpu()
    checkpoint["ema"] = None
    checkpoint["optimizer"] = None
    checkpoint["best_fitness"] = None
    checkpoint["updates"] = None
    torch.save(checkpoint, output_path)
    return {"source": str(source_path), "output": str(output_path), "center_stride": center_head.center_stride}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    print(strip_center_head(args.weights.resolve(), args.output.resolve()))


if __name__ == "__main__":
    main()
