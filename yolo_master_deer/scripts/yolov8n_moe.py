"""YOLOv8n + ES-MoE construction and pretrained-weight transfer."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import torch

from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.modules.moe.modules import ES_MOE
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import YAML
from ultralytics.utils.torch_utils import init_seeds


ROOT = Path(__file__).resolve().parents[1]
MOE_CONFIG = ROOT / "configs" / "yolov8n-moe.yaml"
BASE_CONFIG = Path(__file__).resolve().parents[2] / "ultralytics" / "cfg" / "models" / "v8" / "yolov8.yaml"
MOE_AFTER = (2, 4, 6, 8)


def mapped_layer(index: int) -> int:
    """Return a baseline YOLOv8 layer's index after four inserted MoE blocks."""
    return index + sum(index > stage for stage in MOE_AFTER)


def mapped_key(key: str) -> str:
    """Map a baseline model state key into the graph with inserted MoE blocks."""
    parts = key.split(".")
    if len(parts) > 1 and parts[0] == "model" and parts[1].isdigit():
        parts[1] = str(mapped_layer(int(parts[1])))
    return ".".join(parts)


def validate_source(source: DetectionModel) -> None:
    """Require the official, unmodified YOLOv8n detection architecture."""
    expected = YAML.load(BASE_CONFIG)
    if not isinstance(source, DetectionModel) or len(source.model) != 23:
        raise ValueError("yolov8n_moe requires the standard YOLOv8n detection checkpoint")
    if source.yaml.get("backbone") != expected["backbone"] or source.yaml.get("head") != expected["head"]:
        raise ValueError("Pretrained source is not the standard YOLOv8 architecture")
    if source.model[0].conv.out_channels != 16 or source.end2end or source.model[-1].reg_max != 16:
        raise ValueError("Expected nano YOLOv8 with the standard reg_max=16 detection head")
    if any(isinstance(module, ES_MOE) for module in source.modules()):
        raise ValueError("Source checkpoint already contains ES_MOE; use the plain yolov8n.pt checkpoint")


def build_model(source: DetectionModel, nc: int, seed: int, verbose: bool = False):
    """Initialize shared YOLOv8n tensors from pretrained weights and insert four new ES_MOE blocks."""
    validate_source(source)
    if nc != 1:
        raise ValueError("The deer comparison pipeline currently expects a single-class dataset")
    init_seeds(seed, deterministic=True)

    base_cfg = deepcopy(YAML.load(BASE_CONFIG))
    base_cfg.update(scale="n", reg_max=16, end2end=False)
    baseline = DetectionModel(base_cfg, nc=nc, verbose=verbose)
    source_state = source.float().state_dict()
    baseline_state = baseline.state_dict()
    loaded, skipped = {}, []
    head_index = len(baseline.model) - 1
    for key, target_tensor in baseline_state.items():
        source_tensor = source_state.get(key)
        if source_tensor is not None and source_tensor.shape == target_tensor.shape:
            loaded[key] = source_tensor
        elif key.startswith(f"model.{head_index}.cv3."):
            skipped.append(key)
        else:
            raise ValueError(f"Unexpected YOLOv8n pretrained incompatibility: {key}")
    baseline.load_state_dict(loaded, strict=False)

    target = DetectionModel(str(MOE_CONFIG), nc=nc, verbose=verbose)
    target_state = target.state_dict()
    transfer = {mapped_key(key): value for key, value in baseline.state_dict().items()}
    for key, value in transfer.items():
        if key not in target_state or target_state[key].shape != value.shape:
            raise ValueError(f"Pretrained layer mapping failed for {key}")
    missing, unexpected = target.load_state_dict(transfer, strict=False)
    moe_indices = tuple(i + offset + 1 for offset, i in enumerate(MOE_AFTER))
    moe_prefixes = tuple(f"model.{index}." for index in moe_indices)
    if unexpected or any(not key.startswith(moe_prefixes) for key in missing):
        raise ValueError(f"Unexpected unmapped model tensors: missing={missing}, unexpected={unexpected}")
    if not all(torch.equal(target.state_dict()[mapped_key(key)], value) for key, value in baseline.state_dict().items()):
        raise RuntimeError("Transferred YOLOv8n tensors failed exact verification")

    report = {
        "architecture": "yolov8n-backbone-p2-p3-p4-p5-esmoe",
        "initialization": "shape-compatible YOLOv8n pretrained tensors; ES_MOE blocks initialized separately",
        "loaded_pretrained_tensors": len(transfer),
        "random_classification_tensors": skipped,
        "random_moe_layers": list(moe_indices),
        "baseline_to_moe_layer_mapping": {str(i): mapped_layer(i) for i in range(len(baseline.model))},
        "moe_positions": ["P2 after C2f", "P3 after C2f", "P4 after C2f", "P5 after C2f before SPPF"],
        "moe_blocks": sum(isinstance(module, ES_MOE) for module in target.modules()),
        "moe_config": str(MOE_CONFIG),
    }
    target.pretrained_report = report
    return target, report


class YOLOv8nMoETrainer(DetectionTrainer):
    """Build YOLOv8n+MoE while loading compatible tensors from yolov8n.pt."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is None:
            raise ValueError("A pretrained YOLOv8n checkpoint is required for yolov8n_moe")
        model, self.pretrained_report = build_model(weights, self.data["nc"], self.args.seed, verbose)
        model.names = self.data["names"]
        return model
