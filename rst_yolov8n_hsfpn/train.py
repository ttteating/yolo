"""Train HFP and SDP ablations on the YOLOv8n RST model."""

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
sys.path.insert(0, str(REPO))

from rst_yolov8n.rst import RST  # noqa: E402
from rst_yolov8n_hsfpn.modules import HFP, SDP  # noqa: E402

VARIANTS = {
    "hfp": {"yaml": "yolov8n-rst-hfp.yaml", "shift": 1, "custom": (14,), "detect": 25, "rst": (23, 24)},
    "sdp": {"yaml": "yolov8n-rst-sdp.yaml", "shift": 1, "custom": (14,), "detect": 25, "rst": (23, 24)},
    "hfp-sdp": {
        "yaml": "yolov8n-rst-hfp-sdp.yaml",
        "shift": 2,
        "custom": (14, 15),
        "detect": 26,
        "rst": (24, 25),
    },
}


def install_modules() -> None:
    """Register custom modules before model parsing and checkpoint loading."""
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
    tasks.HFP = HFP
    tasks.SDP = SDP
    native_parse = tasks.parse_model

    def parse_model(config, ch, verbose=True):
        head = [list(layer) for layer in config["head"]]
        custom_layers = []
        for offset, layer in enumerate(head):
            sources, repeats, module_name, arguments = layer
            index = len(config["backbone"]) + offset
            if module_name == "SDP":
                head[offset] = [sources[0], repeats, "nn.Identity", []]
                custom_layers.append((index, sources, arguments))
        if not custom_layers:
            return native_parse(config, ch, verbose)

        graph, saved = native_parse({**config, "head": head}, ch, verbose)
        for index, sources, arguments in custom_layers:
            module = SDP(*arguments)
            module.i = index
            module.f = sources
            module.type = SDP.__name__
            module.np = sum(parameter.numel() for parameter in module.parameters())
            graph[index] = module
            saved.extend(sources)
        return graph, sorted(set(saved))

    tasks.parse_model = parse_model


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def torch_equal(left, right) -> bool:
    import torch

    return torch.equal(left, right.to(device=left.device, dtype=left.dtype))


def transfer_weights(source, target, variant: str) -> dict:
    from ultralytics.nn.tasks import DetectionModel

    if not isinstance(source, DetectionModel) or len(source.model) != 23:
        raise ValueError("Expected a standard YOLOv8n checkpoint with 23 top-level layers")
    if source.model[0].conv.out_channels != 16 or source.model[-1].reg_max != 16 or source.end2end:
        raise ValueError("Source checkpoint is not a standard nano YOLOv8 detection model")

    specification = VARIANTS[variant]
    detect_index = specification["detect"]
    if len(target.model) != detect_index + 1 or target.model[-1].i != detect_index:
        raise ValueError(f"Unexpected {variant} model graph with {len(target.model)} layers")
    if target.model[-1].f != [detect_index - 2, detect_index - 1, detect_index - 3]:
        raise ValueError(f"Unexpected Detect sources for {variant}: {target.model[-1].f}")

    source_state = source.float().state_dict()
    target_state = target.state_dict()
    remap = {}
    skipped = []
    detect_sources = []
    for key, value in source_state.items():
        if key == "_mixture_loss_ema_buf":
            skipped.append(key)
            continue
        pieces = key.split(".")
        target_key = key
        if len(pieces) > 1 and pieces[0] == "model" and pieces[1].isdigit():
            source_layer = int(pieces[1])
            if source_layer == 22:
                pieces[1] = str(detect_index)
                target_key = ".".join(pieces)
                detect_sources.append((key, target_key))
            elif source_layer >= 14:
                pieces[1] = str(source_layer + specification["shift"])
                target_key = ".".join(pieces)
        if target_key in target_state and target_state[target_key].shape == value.shape:
            remap[target_key] = value
        else:
            skipped.append(key)

    missing, unexpected = target.load_state_dict(remap, strict=False)
    new_layers = tuple(f"model.{index}." for index in specification["custom"] + specification["rst"])
    if unexpected or any(not key.startswith(new_layers) for key in missing):
        raise RuntimeError(f"Unexpected transfer result: missing={missing}, unexpected={unexpected}")
    expected_skips = {"_mixture_loss_ema_buf"}
    if set(skipped) - expected_skips:
        raise RuntimeError(f"Baseline tensors did not map to the target: {sorted(set(skipped) - expected_skips)[:12]}")
    if len(remap) != len(source_state) - len(expected_skips.intersection(skipped)):
        raise RuntimeError("Not every source tensor was transferred")
    for target_key, value in remap.items():
        if not torch_equal(target_state[target_key], value):
            raise RuntimeError(f"Transferred tensor verification failed: {target_key}")

    return {
        "source_tensors": len(source_state),
        "transferred_tensors": len(remap),
        "skipped_source_tensors": skipped,
        "new_layer_prefixes": new_layers,
        "detect_layer_mapping": f"model.22.* -> model.{detect_index}.*",
        "layer_shift_from_14": specification["shift"],
    }


install_modules()

from ultralytics.models.yolo.detect.train import DetectionTrainer  # noqa: E402


class YOLOv8nRSTHSFPNTrainer(DetectionTrainer):
    """Build a selected ablation and load compatible YOLOv8n tensors."""

    variant = "hfp"

    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is None:
            raise ValueError("A paired YOLOv8n baseline checkpoint is required")
        variant = self.variant
        model = super().get_model(cfg=self.args.model, weights=None, verbose=verbose)
        self.pretrained_report = transfer_weights(weights, model, variant)
        model.names = self.data["names"]
        return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", type=Path, default=HERE / "runs")
    parser.add_argument("--name", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-forward", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data, weights = args.data.resolve(), args.weights.resolve()
    if not data.is_file() or not weights.is_file():
        raise FileNotFoundError(f"Missing data YAML or checkpoint: {data}, {weights}")
    dataset = yaml.safe_load(data.read_text(encoding="utf-8"))
    if not isinstance(dataset.get("names"), dict) or len(dataset["names"]) != 1:
        raise ValueError("This experiment entry point expects the one-class deer dataset")

    import torch
    from ultralytics.nn.tasks import DetectionModel, load_checkpoint
    from ultralytics.nn.modules.moe.modules import ES_MOE

    specification = VARIANTS[args.variant]
    model_yaml = HERE / specification["yaml"]
    target = DetectionModel(str(model_yaml), nc=len(dataset["names"]), verbose=False)
    expected_sources = [specification["detect"] - 2, specification["detect"] - 1, specification["detect"] - 3]
    rst_count = sum(isinstance(module, RST) for module in target.modules())
    hfp_count = sum(isinstance(module, HFP) for module in target.modules())
    sdp_count = sum(isinstance(module, SDP) for module in target.modules())
    expected_hfp = int(args.variant in {"hfp", "hfp-sdp"})
    expected_sdp = int(args.variant in {"sdp", "hfp-sdp"})
    if target.model[-1].f != expected_sources or target.stride.tolist() != [8.0, 16.0, 32.0]:
        raise RuntimeError(f"Unexpected detection graph: from={target.model[-1].f}, stride={target.stride}")
    if (rst_count, hfp_count, sdp_count) != (2, expected_hfp, expected_sdp):
        raise RuntimeError(f"Unexpected module counts: RST={rst_count}, HFP={hfp_count}, SDP={sdp_count}")
    if sum(isinstance(module, ES_MOE) for module in target.modules()):
        raise RuntimeError("The isolated RST model must not contain ES_MOE modules")

    source, _ = load_checkpoint(str(weights))
    transfer_report = transfer_weights(source, target, args.variant)
    print(yaml.safe_dump({
        "variant": args.variant,
        "layers": len(target.model),
        "detect_from": target.model[-1].f,
        "stride": target.stride.tolist(),
        "modules": {"rst": rst_count, "hfp": hfp_count, "sdp": sdp_count},
        "transfer": transfer_report,
        "weights_sha256": sha256(weights),
    }, sort_keys=False))

    if args.smoke_forward:
        target.train()
        smoke_device = "cuda:0" if args.device != "cpu" and torch.cuda.is_available() else "cpu"
        target.to(smoke_device)
        for height, width in ((256, 256), (320, 256)):
            image = torch.rand(1, 3, height, width, device=smoke_device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=smoke_device.startswith("cuda")):
                prediction = target(image)
            loss = prediction["boxes"].float().square().mean() + prediction["scores"].float().square().mean()
            loss.backward()
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Nonfinite synthetic loss for input {(height, width)}")
            for module in target.modules():
                if isinstance(module, (HFP, SDP)) and (module.gain.grad is None or not torch.isfinite(module.gain.grad)):
                    raise RuntimeError(f"Missing or nonfinite residual-gain gradient in {type(module).__name__}")
            target.zero_grad(set_to_none=True)
        print(f"synthetic square and rectangular forward/backward OK on {smoke_device}")

    if args.dry_run:
        return

    from ultralytics import YOLO

    del source, target
    YOLOv8nRSTHSFPNTrainer.variant = args.variant
    model = YOLO(str(model_yaml), task="detect")
    model.train(
        trainer=YOLOv8nRSTHSFPNTrainer,
        data=str(data),
        epochs=args.epochs,
        patience=20,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        deterministic=True,
        optimizer="AdamW",
        lr0=5e-5,
        lrf=0.01,
        momentum=0.9,
        weight_decay=0.001,
        warmup_epochs=5.0,
        cos_lr=True,
        nbs=64,
        freeze=0,
        amp=True,
        dfl=0.0,
        mosaic=1.0,
        close_mosaic=10,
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
        "model_choice": f"yolov8n_rst_{args.variant}",
        "variant": args.variant,
        "model_yaml": str(model_yaml),
        "model_yaml_sha256": sha256(model_yaml),
        "weights": str(weights),
        "weights_sha256": sha256(weights),
        "data": str(data),
        "data_sha256": sha256(data),
        "train_args": dict(vars(model.trainer.args)),
        "pretrained_mapping": getattr(model.trainer, "pretrained_report", transfer_report),
        "module_counts": {"rst": rst_count, "hfp": hfp_count, "sdp": sdp_count},
        "detect_from": model.trainer.model.model[-1].f,
        "strides": model.trainer.model.stride.tolist(),
        "esmoe_blocks": 0,
    }
    (save_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Training complete: {save_dir}")


if __name__ == "__main__":
    main()
