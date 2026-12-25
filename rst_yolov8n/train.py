"""Train the isolated YOLOv8n P3/P4 RST variant."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ULTRALYTICS = next(path for path in REPO.iterdir() if path.name.lower() == "ultralytics")
sys.path.insert(0, str(REPO))

from rst_yolov8n.rst import RST


def install_local_ultralytics() -> None:
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO / "yolo_master_deer"))
    if "ultralytics" in sys.modules:
        imported = Path(sys.modules["ultralytics"].__file__).resolve()
        if ULTRALYTICS not in imported.parents:
            raise RuntimeError(f"A different ultralytics package was imported first: {imported}")
    else:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "ultralytics", ULTRALYTICS / "__init__.py", submodule_search_locations=[str(ULTRALYTICS)]
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load local Ultralytics package at {ULTRALYTICS}")
        package = importlib.util.module_from_spec(spec)
        sys.modules["ultralytics"] = package
        spec.loader.exec_module(package)
    from ultralytics.nn import tasks

    tasks.RST = RST


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


install_local_ultralytics()

from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel

MODEL_CFG = HERE / "yolov8n-rst.yaml"
RST_PREFIXES = ("model.22.", "model.23.")


class YOLOv8nRSTTrainer(DetectionTrainer):
    """Build the experiment detector directly from the official checkpoint."""

    model_cfg = MODEL_CFG
    model_type = DetectionModel
    detect_from = (22, 23, 21)
    center_prefixes = ()
    center_stride = None

    def build_pretrained_model(self, weights, names, channels, verbose=False):
        if weights is None:
            raise ValueError("The official YOLOv8n checkpoint is required")
        model = self.model_type(str(self.model_cfg), nc=len(names), ch=channels, verbose=verbose)
        model.names = names
        self.pretrained_report = transfer_weights(weights, model, self.center_prefixes)
        head = model.model[-1]
        if (
            sum(isinstance(module, RST) for module in model.modules()) != 2
            or tuple(head.f) != self.detect_from
            or model.stride.tolist() != [8, 16, 32]
            or getattr(head, "center_stride", None) != self.center_stride
        ):
            raise RuntimeError("Unexpected RST graph, head inputs or stride")
        self.pretrained_report["graph"] = {
            "rst_blocks": 2,
            "detect_from": head.f,
            "stride": model.stride.tolist(),
            "center_stride": self.center_stride,
        }
        return model

    def get_model(self, cfg=None, weights=None, verbose=True):
        return self.build_pretrained_model(weights, self.data["names"], self.data["channels"], verbose)


def transfer_weights(source, target, center_prefixes=()) -> dict:
    """Transfer shared tensors and audit the reasons for every excluded tensor."""
    if not isinstance(source, DetectionModel) or len(source.model) != 23:
        raise ValueError("Expected a standard YOLOv8n checkpoint with 23 layers")
    source_head = source.model[-1]
    if (source.model[0].conv.out_channels, source_head.nc, source_head.reg_max, source.end2end) != (16, 80, 16, False):
        raise ValueError("Expected the official 80-class YOLOv8n detector")
    if source_head.f != [15, 18, 21] or source.stride.tolist() != [8, 16, 32]:
        raise ValueError("Unexpected source detection wiring")
    if set(source.names.values()) & set(target.names.values()):
        raise ValueError("Expected a deer class outside the checkpoint's COCO classes")

    source_state = source.float().state_dict()
    target_state = target.state_dict()
    transferred, skipped = {}, {}
    new_classification = set()
    for key, value in source_state.items():
        if key == "_mixture_loss_ema_buf":
            skipped[key] = {"reason": "training statistic"}
            continue
        target_key = key.replace("model.22.", "model.24.", 1) if key.startswith("model.22.") else key
        if target_key not in target_state:
            raise RuntimeError(f"No matching destination for {key}")
        dest = target_state[target_key]
        if dest.shape == value.shape:
            transferred[target_key] = value
        elif key.startswith("model.22.cv3."):
            new_classification.add(target_key)
            skipped[key] = {
                "reason": "80-class COCO classifier and one-class deer classifier have different shapes",
                "source_shape": list(value.shape),
                "target_shape": list(dest.shape),
                "target_tensor": target_key,
            }
        else:
            raise RuntimeError(f"Incompatible shared tensor {key}: {tuple(value.shape)} -> {tuple(dest.shape)}")

    missing, unexpected = target.load_state_dict(transferred, strict=False)
    if unexpected or any(
        key not in new_classification and not key.startswith(RST_PREFIXES + center_prefixes) for key in missing
    ):
        raise RuntimeError(f"Unexpected transfer result: missing={missing}, unexpected={unexpected}")
    for key, value in transferred.items():
        if not torch.equal(target_state[key], value.to(target_state[key])):
            raise RuntimeError(f"Transferred tensor verification failed: {key}")

    parameter_names = set(dict(target.named_parameters()))
    initialization = {
        "rst": {
            "tensors": sorted(key for key in missing if key.startswith(RST_PREFIXES)),
            "method": "Existing RST constructors, including truncated-normal relative position bias",
        },
        "deer_classifier": {
            "tensors": sorted(new_classification),
            "method": "Native Detect initialization for incompatible classifier tensors and its class bias prior",
        },
    }
    if center_prefixes:
        initialization["center"] = {
            "tensors": sorted(key for key in missing if key.startswith(center_prefixes)),
            "method": "Existing CenterDetect initialization, output weight normal(0, 0.01), foreground prior 0.01",
        }
    return {
        "source_tensors": len(source_state),
        "transferred_tensors": len(transferred),
        "transferred_parameter_tensors": len(parameter_names & transferred.keys()),
        "transferred_parameter_elements": sum(
            target_state[key].numel() for key in parameter_names & transferred.keys()
        ),
        "untransferred_source_tensors": skipped,
        "untransferred_target_tensors": sorted(missing),
        "untransferred_target_parameters": sorted(parameter_names.intersection(missing)),
        "detect_layer_mapping": "model.22 -> model.24",
        "initialization": initialization,
    }


def main():
    from rst_yolov8n.protocol import run_experiment

    run_experiment(YOLOv8nRSTTrainer, HERE, "yolov8n_rst")


if __name__ == "__main__":
    main()
