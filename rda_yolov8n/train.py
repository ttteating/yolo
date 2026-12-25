"""Train the isolated YOLOv8n P3/P4 RDA variant."""

from __future__ import annotations

import torch

from rst_yolov8n import train as rst_train
from rst_yolov8n.train import DetectionModel, install_local_ultralytics

install_local_ultralytics()

from rda_yolov8n.rda import RDA
from ultralytics.nn import tasks

tasks.RDA = RDA

HERE = rst_train.REPO / "rda_yolov8n"
MODEL_CFG = HERE / "yolov8n-rda.yaml"
RDA_PREFIXES = ("model.22.", "model.23.")


class YOLOv8nRDATrainer(rst_train.YOLOv8nRSTTrainer):
    """Build an RDA detector and transfer compatible YOLOv8n checkpoint tensors."""

    model_cfg = MODEL_CFG
    detect_from = (22, 23, 21)

    def build_pretrained_model(self, weights, names, channels, verbose=False):
        if weights is None:
            raise ValueError("The official YOLOv8n checkpoint is required")
        model = self.model_type(str(self.model_cfg), nc=len(names), ch=channels, verbose=verbose)
        model.names = names
        self.pretrained_report = transfer_weights(weights, model)
        head = model.model[-1]
        if (
            sum(isinstance(module, RDA) for module in model.modules()) != 2
            or tuple(head.f) != self.detect_from
            or model.stride.tolist() != [8, 16, 32]
        ):
            raise RuntimeError("Unexpected RDA graph, Detect inputs or stride")
        self.pretrained_report["graph"] = {
            "rda_blocks": 2,
            "detect_from": head.f,
            "stride": model.stride.tolist(),
        }
        return model

    def get_model(self, cfg=None, weights=None, verbose=True):
        return self.build_pretrained_model(weights, self.data["names"], self.data["channels"], verbose)


def transfer_weights(source, target) -> dict:
    """Transfer matching baseline weights and record new or class-specific tensors."""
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
        destination = target_state[target_key]
        if destination.shape == value.shape:
            transferred[target_key] = value
        elif key.startswith("model.22.cv3."):
            new_classification.add(target_key)
            skipped[key] = {
                "reason": "80-class COCO classifier and one-class deer classifier have different shapes",
                "source_shape": list(value.shape),
                "target_shape": list(destination.shape),
                "target_tensor": target_key,
            }
        else:
            raise RuntimeError(f"Incompatible shared tensor {key}: {tuple(value.shape)} -> {tuple(destination.shape)}")

    missing, unexpected = target.load_state_dict(transferred, strict=False)
    if unexpected or any(
        key not in new_classification and not key.startswith(RDA_PREFIXES) for key in missing
    ):
        raise RuntimeError(f"Unexpected transfer result: missing={missing}, unexpected={unexpected}")
    for key, value in transferred.items():
        if not torch.equal(target_state[key], value.to(target_state[key])):
            raise RuntimeError(f"Transferred tensor verification failed: {key}")

    parameter_names = set(dict(target.named_parameters()))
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
        "initialization": {
            "rda": {
                "tensors": sorted(key for key in missing if key.startswith(RDA_PREFIXES)),
                "method": "Official Deformable DETR MSDeformAttn initialization with residual scales at 1e-3",
            },
            "deer_classifier": {
                "tensors": sorted(new_classification),
                "method": "Native Detect initialization for class-specific tensors",
            },
        },
    }


def main():
    """Run the RDA experiment with the established paired baseline protocol."""
    from rst_yolov8n.protocol import run_experiment

    run_experiment(YOLOv8nRDATrainer, HERE, "yolov8n_rda")


if __name__ == "__main__":
    main()
