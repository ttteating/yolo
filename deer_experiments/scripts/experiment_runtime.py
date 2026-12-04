"""Experiment model construction and explicit pretrained layer mapping."""

from copy import deepcopy
from pathlib import Path

import torch

from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.nn.mixture_loss import has_routed_modules
from ultralytics.utils import YAML
from ultralytics.utils.torch_utils import init_seeds


ROOT = Path(__file__).resolve().parents[1]
MOE_CONFIG = ROOT / "configs/models/yolov8n-moe.yaml"
BASE_CONFIG = ROOT / "YOLO-Master/ultralytics/cfg/models/v8/yolov8.yaml"
EXPERIMENTS = ("baseline", "moe", "moe_aux")
MOE_AFTER = (2, 4, 6, 8)
MOE_LAYERS = tuple(index + offset + 1 for offset, index in enumerate(MOE_AFTER))


def mapped_layer(index):
    """Insert ES_MOE after each backbone C2f stage, before the original SPPF."""
    return index + sum(index > stage for stage in MOE_AFTER)


def mapped_key(key):
    """Map original YOLOv8 parameter keys to the four-block backbone graph."""
    parts = key.split(".")
    if parts[0] == "model" and parts[1].isdigit():
        index = int(parts[1])
        parts[1] = str(mapped_layer(index))
    return ".".join(parts)


def validate_source(source):
    if not isinstance(source, DetectionModel) or has_routed_modules(source):
        raise ValueError("Use an unmodified YOLOv8n detection pretrained checkpoint")
    if len(source.model) != 23 or source.model[0].conv.out_channels != 16:
        raise ValueError("These experiments currently support YOLOv8n only; use yolov8n.pt")
    # Official checkpoints may omit yaml_file; it is provenance, not architecture.
    expected = YAML.load(BASE_CONFIG)
    if any(source.yaml.get(section) != expected[section] for section in ("backbone", "head")):
        raise ValueError("Expected the standard YOLOv8 backbone and detection head; use yolov8n.pt")
    if source.end2end or source.model[-1].reg_max != 16:
        raise ValueError("Expected the standard YOLOv8 head with reg_max=16")


def build_model(source, experiment, nc, seed, deterministic=True, verbose=False):
    """Build common single-class weights first, then copy them into either graph."""
    validate_source(source)
    if experiment not in EXPERIMENTS or nc != 1:
        raise ValueError("Expected baseline/moe/moe_aux and a single-class dataset")
    init_seeds(seed, deterministic=deterministic)
    cfg = YAML.load(BASE_CONFIG)
    cfg.update(scale="n", reg_max=16, end2end=False)
    common = DetectionModel(deepcopy(cfg), nc=nc, verbose=verbose)
    # Retain provenance even though the construction uses an in-memory dictionary.
    common.yaml["yaml_file"] = str(BASE_CONFIG)
    source_state = source.float().state_dict()
    common_state = common.state_dict()
    loaded, skipped = {}, []
    for key, value in common_state.items():
        candidate = source_state.get(key)
        if candidate is not None and candidate.shape == value.shape:
            loaded[key] = candidate
        elif key.startswith("model.22.cv3."):
            # COCO -> deer changes classification output and possibly hidden widths.
            skipped.append(key)
        else:
            raise ValueError(f"Unexpected pretrained incompatibility outside classification branch: {key}")
    common.load_state_dict(loaded, strict=False)
    report = {
        "source": "YOLOv8n checkpoint", "seed": seed,
        "loaded_pretrained_tensors": len(loaded),
        "random_classification_tensors": skipped,
        "classification_note": "Shape-compatible tensors loaded; class-specific incompatible tensors initialized once",
        "inserted_layers": [] if experiment == "baseline" else list(MOE_LAYERS),
        "architecture": "yolov8n" if experiment == "baseline" else "yolov8n-backbone-p2-p3-p4-p5-esmoe",
    }
    if experiment == "baseline":
        report["shared_tensors_verified"] = len(common_state)
        common.pretrained_report = report
        return common, report

    target = DetectionModel(str(MOE_CONFIG), nc=nc, verbose=verbose)
    baseline_state, target_state = common.state_dict(), target.state_dict()
    transfer = {mapped_key(key): value for key, value in baseline_state.items()}
    for key, value in transfer.items():
        if key not in target_state or value.shape != target_state[key].shape:
            raise ValueError(f"Shared-layer mapping failed: {key}")
    missing, unexpected = target.load_state_dict(transfer, strict=False)
    moe_prefixes = tuple(f"model.{index}." for index in MOE_LAYERS)
    if unexpected or any(not key.startswith(moe_prefixes) for key in missing):
        raise ValueError(f"Mapping left unexpected shared layers: missing={missing}, unexpected={unexpected}")
    actual = target.state_dict()
    if not all(torch.equal(actual[mapped_key(key)], value) for key, value in baseline_state.items()):
        raise RuntimeError("Shared weights do not exactly match the initialized baseline")
    report.update(
        shared_tensors_verified=len(transfer), random_moe_tensors=missing,
        mapping={str(i): mapped_layer(i) for i in range(23)},
        moe={"implementation": "ultralytics.nn.modules.moe.modules.ES_MOE",
             "reference_config": "ultralytics/cfg/models/master/v0/det/yolo-master-n.yaml",
             "experts": 4, "top_k": 2, "shared_expert": False, "residual": False,
             "expert_kernel_sizes": [3, 5, 7, 9], "reduction": 8,
             "layers": list(MOE_LAYERS), "after_baseline_layers": list(MOE_AFTER),
             "positions": ["backbone_p2", "backbone_p3", "backbone_p4", "backbone_p5_before_sppf"],
             "training_dispatch": "dense_compute_masked_topk_weights",
             "inference_dispatch": "dense_compute_masked_topk_weights",
             "evaluation_reference": "scripts/reproduce/_reproduce_common.py:_make_dense_inference_callback",
             "dynamic_threshold": 0.4, "use_sparse_inference": False,
             "auxiliary": "repository_gshard_balance_with_ema_normalization_and_budget"},
    )
    target.pretrained_report = report
    return target, report


class BaselineTrainer(DetectionTrainer):
    experiment = "baseline"

    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is None:
            raise ValueError("A pretrained source model is required")
        model, self.pretrained_report = build_model(
            weights, self.experiment, self.data["nc"], self.args.seed,
            deterministic=self.args.deterministic, verbose=verbose,
        )
        model.names = self.data["names"]
        return model


class MoETrainer(BaselineTrainer):
    experiment = "moe"


class MoEAuxTrainer(BaselineTrainer):
    experiment = "moe_aux"


TRAINERS = {"baseline": BaselineTrainer, "moe": MoETrainer, "moe_aux": MoEAuxTrainer}
