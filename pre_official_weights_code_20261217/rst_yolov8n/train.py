"""Train the isolated YOLOv8n P3/P4 RST variant."""

from __future__ import annotations
import argparse, hashlib, json, os, sys
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ULTRALYTICS = next(
    (path for path in REPO.iterdir() if path.name.lower() == "ultralytics"),
    REPO.parent / "Ultralytics",
)
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(REPO))
from rst_yolov8n.rst import RST


def install_local_ultralytics():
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


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


install_local_ultralytics()
from ultralytics.models.yolo.detect.train import DetectionTrainer


class YOLOv8nRSTTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is None:
            raise ValueError("A trained YOLOv8n checkpoint is required for RST fine-tuning")
        model = super().get_model(cfg=str(HERE / "yolov8n-rst.yaml"), weights=None, verbose=verbose)
        self.pretrained_report = transfer_weights(weights, model)
        model.names = self.data["names"]
        return model


def transfer_weights(source, target):
    from ultralytics.nn.tasks import DetectionModel

    if not isinstance(source, DetectionModel) or len(source.model) != 23:
        raise ValueError("Expected a standard YOLOv8n checkpoint with 23 top-level layers")
    if source.model[0].conv.out_channels != 16 or source.model[-1].reg_max != 16 or source.end2end:
        raise ValueError("Source checkpoint is not a standard nano YOLOv8 detection model")
    source_state = source.float().state_dict()
    target_state = target.state_dict()
    remap = {}
    ignored = []
    for key, value in source_state.items():
        if key == "_mixture_loss_ema_buf":
            ignored.append(key)
            continue
        pieces = key.split(".")
        if len(pieces) > 1 and pieces[0] == "model" and pieces[1].isdigit() and int(pieces[1]) == 22:
            pieces[1] = "24"
            key = ".".join(pieces)
        if key in target_state and target_state[key].shape == value.shape:
            remap[key] = value
    missing, unexpected = target.load_state_dict(remap, strict=False)
    allowed = ("model.22.", "model.23.")
    if unexpected or any(not key.startswith(allowed) for key in missing):
        raise RuntimeError(f"Unexpected pretrained transfer result: missing={missing}, unexpected={unexpected}")
    if len(remap) + len(ignored) != len(source_state):
        raise RuntimeError(
            f"Baseline tensors failed transfer, including {sorted(set(source_state) - set(remap) - set(ignored))[:12]}"
        )
    for key, value in source_state.items():
        if key in ignored:
            continue
        pieces = key.split(".")
        if len(pieces) > 1 and pieces[0] == "model" and pieces[1] == "22":
            pieces[1] = "24"
        if not torch_equal(target_state[".".join(pieces)], value):
            raise RuntimeError(f"Transferred tensor verification failed: {key}")
    return {
        "source_tensors": len(source_state),
        "transferred_tensors": len(remap),
        "ignored_source_buffers": ignored,
        "new_rst_parameters": ["model.22.*", "model.23.*"],
        "detect_layer_mapping": "model.22.* -> model.24.*",
    }


def torch_equal(left, right):
    import torch

    return torch.equal(left, right.to(device=left.device, dtype=left.dtype))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=REPO.parent / "yolo_master_deer" / "weights" / "yolov8n.pt")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--lr0", type=float, default=5e-5)
    p.add_argument("--mosaic", type=float, default=1.0)
    p.add_argument("--close-mosaic", type=int, default=10)
    p.add_argument("--project", type=Path, default=HERE / "runs")
    p.add_argument("--name", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--smoke-forward", action="store_true")
    return p.parse_args()


def main():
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

    cfg = str(HERE / "yolov8n-rst.yaml")
    target = DetectionModel(cfg, nc=len(dataset["names"]), verbose=False)
    if sum(isinstance(m, RST) for m in target.modules()) != 2:
        raise RuntimeError("Expected two RST modules on P3/P4")
    if target.model[-1].f != [22, 23, 21] or target.stride.tolist() != [8.0, 16.0, 32.0]:
        raise RuntimeError("Unexpected RST detection wiring or strides")
    if sum(isinstance(m, ES_MOE) for m in target.modules()):
        raise RuntimeError("The isolated RST model must not contain ES_MOE modules")
    source, _ = load_checkpoint(weights)
    report = transfer_weights(source, target)
    print(
        yaml.safe_dump(
            {
                "layers": len(target.model),
                "detect_from": target.model[-1].f,
                "stride": target.stride.tolist(),
                "rst_modules": 2,
                "transfer": report,
                "weights_sha256": sha256(weights),
            },
            sort_keys=False,
        )
    )
    if args.smoke_forward:
        target.train()
        pred = target(torch.rand(1, 3, 256, 256))
        loss = pred["boxes"].float().square().mean() + pred["scores"].float().square().mean()
        loss.backward()
        if any(p.grad is None for m in target.modules() if isinstance(m, RST) for p in m.parameters()):
            raise RuntimeError("At least one RST parameter received no gradient")
    if args.dry_run:
        return
    from ultralytics import YOLO

    model = YOLO(cfg, task="detect")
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
    save = Path(model.trainer.save_dir)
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
        "pretrained_mapping": getattr(model.trainer, "pretrained_report", report),
        "rst_blocks": 2,
        "esmoe_blocks": 0,
    }
    (save / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
