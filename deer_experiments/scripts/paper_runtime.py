"""Validate and transfer complete nano checkpoints for the paper-model comparison."""

from copy import deepcopy
from pathlib import Path

import torch
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.nn.modules.moe.modules import ES_MOE
from ultralytics.utils import YAML
from ultralytics.utils.torch_utils import init_seeds

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    "paper_baseline": ROOT / "YOLO-Master/ultralytics/cfg/models/12/yolo12.yaml",
    "paper_master": ROOT / "YOLO-Master/ultralytics/cfg/models/master/v0/det/yolo-master-n.yaml",
}


def validate_source(source, experiment):
    expected = YAML.load(CONFIGS[experiment])
    if not isinstance(source, DetectionModel):
        raise ValueError("Expected a detection checkpoint")
    for section in ("backbone", "head"):
        if source.yaml.get(section) != expected[section]:
            raise ValueError(f"Checkpoint {section} differs from {CONFIGS[experiment]}; refusing silent substitution")
    if source.model[0].conv.out_channels != 16 or source.end2end or source.model[-1].reg_max != 16:
        raise ValueError("Expected a nano checkpoint with a standard reg_max=16 detection head")
    count = sum(isinstance(m, ES_MOE) for m in source.modules())
    if count != (4 if experiment == "paper_master" else 0):
        raise ValueError(f"Unexpected ES_MOE count: {count}")


def build_model(source, experiment, seed=42, deterministic=True):
    """Keep all compatible pretrained tensors, including trained experts and router."""
    validate_source(source, experiment)
    init_seeds(seed, deterministic=deterministic)
    cfg = deepcopy(source.yaml)
    cfg.update(scale="n", end2end=False, reg_max=16)
    target = DetectionModel(cfg, nc=1, verbose=False)
    # A checkpoint stores actual module objects, not just YAML. Published ES_MOE
    # routers may have different Sequential indices from today's constructors.
    # Preserve each complete trained block rather than reconstructing it and
    # silently losing legacy router/expert tensors.
    preserved = []
    for index, layer in enumerate(target.model):
        if not isinstance(layer, ES_MOE):
            continue
        source_layer = source.model[index]
        if not isinstance(source_layer, ES_MOE):
            raise ValueError(f"Expected a pretrained ES_MOE at layer {index}")
        for name, module in source_layer.named_modules():
            if isinstance(module, torch.nn.Conv2d) and not isinstance(getattr(module, "weight", None), torch.Tensor):
                raise ValueError(f"Missing pretrained convolution outside classification branch: model.{index}.{name}.weight")
        target.model[index] = deepcopy(source_layer).float()
        preserved.append(index)
    source_state = source.float().state_dict()
    transferred, skipped = {}, []
    head = len(target.model) - 1
    for key, tensor in target.state_dict().items():
        candidate = source_state.get(key)
        if candidate is not None and candidate.shape == tensor.shape:
            transferred[key] = candidate
        elif key.startswith(f"model.{head}.cv3."):
            skipped.append(key)
        else:
            detail = "missing" if candidate is None else f"source={tuple(candidate.shape)}, target={tuple(tensor.shape)}"
            raise ValueError(f"Missing/incompatible pretrained tensor outside classification branch: {key} ({detail})")
    target.load_state_dict(transferred, strict=False)
    actual = target.state_dict()
    if not all(torch.equal(actual[key], tensor) for key, tensor in transferred.items()):
        raise RuntimeError("Pretrained transfer verification failed")
    moe_prefixes = tuple(f"model.{index}." for index in preserved)
    source_moe_keys = {key for key in source_state if key.startswith(moe_prefixes)} if preserved else set()
    if any(key not in actual or not torch.equal(actual[key], source_state[key]) for key in source_moe_keys):
        raise RuntimeError("A pretrained expert/router tensor was lost or changed")
    disable_sparse(target)
    report = {
        "architecture": "yolo12n" if experiment == "paper_baseline" else "yolo-master-v0-esmoe-n",
        "initialization": "complete pretrained checkpoint; includes experts/router for Master",
        "loaded_pretrained_tensors": len(transferred),
        "random_classification_tensors": skipped,
        "esmoe_blocks": sum(isinstance(m, ES_MOE) for m in target.modules()),
        "preserved_checkpoint_moe_layers": preserved,
        "verified_pretrained_moe_tensors": len(source_moe_keys),
        "moe_loading": "deepcopy complete checkpoint blocks; retain original router/expert structure and all state tensors",
        "validation_dispatch": "dense compute, masked Top-K; matches repository reproduction workaround",
        "scope": "whole pretrained model transfer comparison; not an isolated MoE ablation or exact paper reproduction",
    }
    target.pretrained_report = report
    return target, report


def disable_sparse(model):
    for module in model.modules():
        if isinstance(module, ES_MOE):
            module.use_sparse_inference = False


def dense_validation(trainer):
    """Apply repository reproduction workaround to live weights and EMA."""
    disable_sparse(trainer.model)
    if getattr(trainer, "ema", None) is not None:
        disable_sparse(trainer.ema.ema)


class PaperTrainer(DetectionTrainer):
    experiment = "paper_baseline"

    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is None or self.data["nc"] != 1:
            raise ValueError("Requires a full pretrained checkpoint and the single-class deer dataset")
        model, self.pretrained_report = build_model(
            weights, self.experiment, self.args.seed, self.args.deterministic,
        )
        model.names = self.data["names"]
        return model


class PaperMasterTrainer(PaperTrainer):
    experiment = "paper_master"


TRAINERS = {"paper_baseline": PaperTrainer, "paper_master": PaperMasterTrainer}
