"""Train the isolated YOLOv8n P3/P4 RST variant."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import yaml


HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ULTRALYTICS = next(path for path in REPO.iterdir() if path.name.lower() == "ultralytics")
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(REPO))

from rst_yolov8n.rst import RST  # noqa: E402

def install_local_ultralytics() -> None:
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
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
    import ultralytics.nn.tasks as tasks

    tasks.RST = RST


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


install_local_ultralytics()

from ultralytics.models.yolo.detect.train import DetectionTrainer  # noqa: E402


class YOLOv8nRSTTrainer(DetectionTrainer):
    """Build the P3/P4 RST graph and transfer compatible YOLOv8n tensors."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is None:
            raise ValueError("A trained YOLOv8n checkpoint is required for RST fine-tuning")
        model = super().get_model(cfg=str(HERE / "yolov8n-rst.yaml"), weights=None, verbose=verbose)
        self.pretrained_report = transfer_weights(weights, model)
        model.names = self.data["names"]
        return model


def transfer_weights(source, target) -> dict:
    from ultralytics.nn.tasks import DetectionModel

    if not isinstance(source, DetectionModel) or len(source.model) != 23:
        raise ValueError("Expected a standard YOLOv8n checkpoint with 23 top-level layers")
    if source.model[0].conv.out_channels != 16 or source.model[-1].reg_max != 16 or source.end2end:
        raise ValueError("Source checkpoint is not a standard nano YOLOv8 detection model")

    source_state = source.float().state_dict()
    target_state = target.state_dict()
    remap = {}
    ignored_source_buffers = []
    for key, value in source_state.items():
        if key == "_mixture_loss_ema_buf":
            ignored_source_buffers.append(key)
            continue
        pieces = key.split(".")
        if len(pieces) > 1 and pieces[0] == "model" and pieces[1].isdigit():
            layer = int(pieces[1])
            if layer == 22:
                pieces[1] = "24"
            key = ".".join(pieces)
        if key in target_state and target_state[key].shape == value.shape:
            remap[key] = value

    missing, unexpected = target.load_state_dict(remap, strict=False)
    permitted_missing = tuple(f"model.{index}." for index in (22, 23))
    if unexpected or any(not key.startswith(permitted_missing) for key in missing):
        raise RuntimeError(f"Unexpected pretrained transfer result: missing={missing}, unexpected={unexpected}")
    if len(remap) + len(ignored_source_buffers) != len(source_state):
        skipped = sorted(set(source_state) - set(remap) - set(ignored_source_buffers))
        raise RuntimeError(f"Baseline tensors failed transfer, including {skipped[:12]}")
    for key, value in source_state.items():
        if key in ignored_source_buffers:
            continue
        pieces = key.split(".")
        if len(pieces) > 1 and pieces[0] == "model" and pieces[1] == "22":
            pieces[1] = "24"
        target_key = ".".join(pieces)
        if not torch_equal(target_state[target_key], value):
            raise RuntimeError(f"Transferred tensor verification failed: {target_key}")

    return {
        "source_tensors": len(source_state),
        "transferred_tensors": len(remap),
        "ignored_source_buffers": ignored_source_buffers,
        "new_rst_parameters": ["model.22.*", "model.23.*"],
        "detect_layer_mapping": "model.22.* -> model.24.*",
    }


def torch_equal(left, right) -> bool:
    import torch

    return torch.equal(left, right.to(device=left.device, dtype=left.dtype))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr0", type=float, default=5e-5)
    parser.add_argument("--mosaic", type=float, default=1.0)
    parser.add_argument("--close-mosaic", type=int, default=10)
    parser.add_argument("--project", type=Path, default=HERE / "runs")
    parser.add_argument("--name", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-forward", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = args.data.resolve()
    weights = args.weights.resolve()
    if not data.is_file() or not weights.is_file():
        raise FileNotFoundError(f"Missing data YAML or checkpoint: {data}, {weights}")
    dataset = yaml.safe_load(data.read_text(encoding="utf-8"))
    if not isinstance(dataset.get("names"), dict) or len(dataset["names"]) != 1:
        raise ValueError("This experiment entry point expects the one-class deer dataset")

    install_local_ultralytics()
    import torch
    from ultralytics.nn.tasks import DetectionModel, load_checkpoint
    from ultralytics.nn.modules.moe.modules import ES_MOE

    model_cfg = str(HERE / "yolov8n-rst.yaml")
    target = DetectionModel(model_cfg, nc=len(dataset["names"]), verbose=False)
    rst_count = sum(isinstance(module, RST) for module in target.modules())
    if rst_count != 2:
        raise RuntimeError(f"Expected two RST modules on P3/P4, found {rst_count}")
    if target.model[-1].f != [22, 23, 21] or target.stride.tolist() != [8.0, 16.0, 32.0]:
        raise RuntimeError(f"Unexpected RST detection wiring or strides: from={target.model[-1].f}, stride={target.stride}")
    if sum(isinstance(module, ES_MOE) for module in target.modules()):
        raise RuntimeError("The isolated RST model must not contain ES_MOE modules")
    source, _ = load_checkpoint(weights)
    transfer_report = transfer_weights(source, target)
    print(
        yaml.safe_dump(
            {
                "layers": len(target.model),
                "detect_from": target.model[-1].f,
                "stride": target.stride.tolist(),
                "rst_modules": rst_count,
                "transfer": transfer_report,
                "weights_sha256": sha256(weights),
            },
            sort_keys=False,
        )
    )
    if args.smoke_forward:
        target.train()
        prediction = target(torch.rand(1, 3, 256, 256))
        loss = prediction["boxes"].float().square().mean() + prediction["scores"].float().square().mean()
        loss.backward()
        rst_modules = [module for module in target.modules() if isinstance(module, RST)]
        if any(parameter.grad is None for module in rst_modules for parameter in module.parameters()):
            raise RuntimeError("At least one RST parameter received no gradient in the synthetic backward pass")
        print(f"synthetic forward/backward OK; loss={float(loss.detach()):.6f}")
    if args.dry_run:
        return

    from ultralytics import YOLO

    model = YOLO(model_cfg, task="detect")
    model.train(
        trainer=YOLOv8nRSTTrainer,
        data=str(data),
        epochs=args.epochs,
        patience=20,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=0.01,
        momentum=0.9,
        weight_decay=0.001,
        warmup_epochs=5.0,
        cos_lr=True,
        nbs=64,
        freeze=0,
        amp=True,
        dfl=0.0,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        copy_paste=0.1,
        fliplr=0.5,
        scale=0.5,
        cache=False,
        project=str(args.project.resolve()),
        name=args.name,
        exist_ok=False,
        pretrained=str(weights),
        resume=False,
        save=True,
        val=True,
        plots=True,
    )
    save_dir = Path(model.trainer.save_dir)
    manifest = {
        "model_choice": "yolov8n_rst",
        "architecture": "YOLOv8n with two-block RST on P3/P4",
        "model_yaml": str(HERE / "yolov8n-rst.yaml"),
        "model_yaml_sha256": sha256(HERE / "yolov8n-rst.yaml"),
        "weights": str(weights),
        "weights_sha256": sha256(weights),
        "data": str(data),
        "data_sha256": sha256(data),
        "train_args": dict(vars(model.trainer.args)),
        "pretrained_mapping": getattr(model.trainer, "pretrained_report", transfer_report),
        "rst_blocks": sum(isinstance(module, RST) for module in model.trainer.model.modules()),
        "esmoe_blocks": 0,
    }
    (save_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Training complete: {save_dir}")


if __name__ == "__main__":
    main()
