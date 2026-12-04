"""Torchvision Faster R-CNN with COCO initialization and the existing YOLO data/metric policy.

YOLO loss gains are inapplicable to the two-stage detector. No YOLO training settings are changed.
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

from common import ROOT, dataset_provenance, load_local_ultralytics, sha256


def describe(settings):
    return {
        "architecture": "torchvision Faster R-CNN ResNet50-FPN",
        "pretrained": "COCO_V1 full detector, strict load before replacing the class predictor",
        "head": "num_classes=2 (background + deer); predictor is reinitialized for this task",
        "normalization": "COCO pretrained ImageNet mean/std and FrozenBatchNorm2d",
        "freeze": "all parameter tensors trainable (freeze=0); FrozenBN buffers remain pretrained",
        "data": "same local YOLODataset augmentation, RGB, normalized YOLO boxes converted to absolute xyxy",
        "optimizer_schedule": "local BaseTrainer AdamW parameter groups, cosine, 5-epoch warmup, nbs=64 accumulation, EMA, AMP, patience=20",
        "architecture_specific": "native RPN/ROI loss and proposal settings; no DFL, MoE auxiliary loss or YOLO box/cls gains",
        "inapplicable_yolo_loss_gains": {k: settings[k] for k in ("box", "cls", "dfl", "moe_aux_gain")},
        "evaluation": "Ultralytics IoU matching and AP at IoU .50:.95; conf=.001, NMS=.7, max_det=300",
    }


def build_model(weights, imgsz, num_classes=2, trained=False):
    import torch
    from torchvision.models.detection import FasterRCNN
    from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.ops.misc import FrozenBatchNorm2d

    backbone = resnet_fpn_backbone(
        backbone_name="resnet50", weights=None, norm_layer=FrozenBatchNorm2d, trainable_layers=5
    )
    model = FasterRCNN(backbone, num_classes=91, min_size=imgsz, max_size=imgsz)
    # torchvision's COCO_V1 factory applies overwrite_eps(model, 0.0).
    for module in model.modules():
        if isinstance(module, FrozenBatchNorm2d):
            module.eps = 0.0
    payload = torch.load(weights, map_location="cpu", weights_only=True)
    if not trained:
        if not sha256(weights).startswith("258fb6c6"):
            raise ValueError("Expected torchvision's full COCO_V1 detector checkpoint (SHA256 prefix 258fb6c6)")
        model.load_state_dict(payload, strict=True)
    predictor = model.roi_heads.box_predictor
    model.roi_heads.box_predictor = FastRCNNPredictor(predictor.cls_score.in_features, num_classes)
    if trained:
        if payload.get("model_choice") != "fasterrcnn":
            raise ValueError("Not a trained Faster R-CNN experiment checkpoint")
        model.load_state_dict(payload["model"], strict=True)
    # Retain freeze=0, matching the existing experiment rather than torchvision's partial-backbone freeze default.
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return model


def collate(batch):
    """Pickleable collate function for Linux and Windows data loader workers."""
    return batch


def build_loader(data, split, cfg, shuffle=False):
    import torch
    from torch.utils.data import DataLoader

    from ultralytics.data.build import seed_worker
    from ultralytics.data.dataset import YOLODataset

    dataset = YOLODataset(
        img_path=data[split],
        data=data,
        imgsz=cfg.imgsz,
        batch_size=cfg.batch,
        augment=shuffle,
        hyp=cfg,
        rect=False,
        cache=False,
        stride=32,
    )
    generator = torch.Generator().manual_seed(cfg.seed)
    return DataLoader(
        dataset,
        batch_size=cfg.batch,
        shuffle=shuffle,
        num_workers=cfg.workers,
        collate_fn=collate,
        worker_init_fn=seed_worker,
        generator=generator,
        pin_memory=True,
        persistent_workers=False,
    )


def convert_batch(batch, device):
    import torch
    from torchvision.ops import box_convert

    images, targets = [], []
    for row in batch:
        image = row["img"].to(device, non_blocking=True).float() / 255
        h, w = image.shape[-2:]
        boxes = box_convert(row["bboxes"].to(device), "cxcywh", "xyxy")
        boxes = boxes * boxes.new_tensor([w, h, w, h])
        boxes[:, 0::2].clamp_(0, w)
        boxes[:, 1::2].clamp_(0, h)
        valid = (boxes[:, 2:] > boxes[:, :2]).all(1)
        labels = row["cls"].reshape(-1).to(device=device, dtype=torch.int64) + 1
        images.append(image)
        targets.append({"boxes": boxes[valid], "labels": labels[valid]})
    return images, targets


def evaluate(model, loader, names, device, save_dir=None):
    import numpy as np
    import torch
    from torchvision.ops import box_iou

    from ultralytics.engine.validator import BaseValidator
    from ultralytics.utils.metrics import DetMetrics

    model.eval()
    model.roi_heads.score_thresh = 0.001
    model.roi_heads.nms_thresh = 0.7
    model.roi_heads.detections_per_img = 300
    matcher = SimpleNamespace(iouv=torch.linspace(0.5, 0.95, 10, device=device))
    metrics = DetMetrics(names=names)
    with torch.inference_mode():
        for batch in loader:
            images, targets = convert_batch(batch, device)
            predictions = model(images)
            for row, prediction, target in zip(batch, predictions, targets):
                pred_cls = prediction["labels"] - 1
                target_cls = target["labels"] - 1
                iou = box_iou(target["boxes"], prediction["boxes"])
                tp = BaseValidator.match_predictions(matcher, pred_cls, target_cls, iou)
                metrics.update_stats(
                    {
                        "tp": tp.cpu().numpy(),
                        "conf": prediction["scores"].cpu().numpy(),
                        "pred_cls": pred_cls.cpu().numpy(),
                        "target_cls": target_cls.cpu().numpy(),
                        "target_img": np.unique(target_cls.cpu().numpy()),
                        "im_name": row["im_file"],
                    }
                )
    if metrics.stats["tp"]:
        metrics.process(save_dir=Path(save_dir or "."), plot=save_dir is not None)
    return {
        "metrics/precision(B)": float(metrics.box.mp),
        "metrics/recall(B)": float(metrics.box.mr),
        "metrics/mAP50(B)": float(metrics.box.map50),
        "metrics/mAP50-95(B)": float(metrics.box.map),
    }


def runtime(settings):
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runtime_config"))
    load_local_ultralytics()
    from ultralytics.cfg import get_cfg
    from ultralytics.utils.torch_utils import select_device

    cfg = get_cfg(overrides=settings)
    if "," in str(cfg.device):
        raise ValueError("The Faster R-CNN adapter currently supports a single device per run")
    return cfg, select_device(str(cfg.device))


def train(weights, dataset_yaml, data, settings):
    from copy import deepcopy

    import numpy as np
    import torch
    import yaml

    cfg, device = runtime(settings)
    from ultralytics.engine.trainer import BaseTrainer
    from ultralytics.utils.torch_utils import EarlyStopping, ModelEMA, init_seeds

    init_seeds(cfg.seed, deterministic=cfg.deterministic)
    save_dir = Path(cfg.project) / cfg.name
    save_dir.mkdir(parents=True, exist_ok=False)
    (save_dir / "weights").mkdir()
    model = build_model(weights, cfg.imgsz, len(data["names"]) + 1).to(device)
    train_loader = build_loader(data, "train", deepcopy(cfg), shuffle=True)
    val_loader = build_loader(data, "val", deepcopy(cfg))
    accumulate = max(round(cfg.nbs / cfg.batch), 1)
    optimizer = BaseTrainer.build_optimizer(
        SimpleNamespace(args=cfg),
        model,
        name=cfg.optimizer,
        lr=cfg.lr0,
        momentum=cfg.momentum,
        decay=cfg.weight_decay * cfg.batch * accumulate / cfg.nbs,
    )
    lf = lambda epoch: ((1 - math.cos(epoch * math.pi / cfg.epochs)) / 2) * (cfg.lrf - 1) + 1
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")
    ema = ModelEMA(model)
    stopper = EarlyStopping(patience=cfg.patience)
    manifest = dict(
        architecture="Faster R-CNN ResNet50-FPN",
        model_choice="fasterrcnn",
        checkpoint=str(weights),
        checkpoint_sha256=sha256(weights),
        dataset=str(dataset_yaml),
        train_args=settings,
        validation_dispatch="torchvision_native",
        adapter=describe(settings),
        **dataset_provenance(dataset_yaml),
    )
    (save_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (save_dir / "args.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    nb, last_step, start = len(train_loader), -1, time.time()
    nw = max(round(cfg.warmup_epochs * nb), 100) if cfg.warmup_epochs > 0 else -1
    best = -float("inf")
    optimizer.zero_grad()
    for epoch in range(cfg.epochs):
        model.train()
        # Evaluation thresholds affect inference only; preserve native training proposals.
        if epoch == cfg.epochs - cfg.close_mosaic:
            train_loader.dataset.close_mosaic(deepcopy(cfg))
        running = 0.0
        for i, batch in enumerate(train_loader):
            ni = i + nb * epoch
            if ni <= nw:
                accumulate = max(1, int(np.interp(ni, [0, nw], [1, cfg.nbs / cfg.batch]).round()))
                for group in optimizer.param_groups:
                    group["lr"] = np.interp(
                        ni,
                        [0, nw],
                        [
                            cfg.warmup_bias_lr if group.get("param_group") == "bias" else 0.0,
                            group["initial_lr"] * lf(epoch),
                        ],
                    )
            images, targets = convert_batch(batch, device)
            with torch.autocast(device_type=device.type, enabled=cfg.amp and device.type == "cuda"):
                losses = model(images, targets)
                loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite Faster R-CNN loss at epoch {epoch + 1}, batch {i}")
            # Ultralytics sums batch loss; torchvision returns a mean over images.
            scaler.scale(loss * len(images)).backward()
            running += loss.detach().item()
            if ni - last_step >= accumulate or i == nb - 1:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                ema.update(model)
                last_step = ni
        metrics = evaluate(ema.ema, val_loader, data["names"], device)
        fitness = metrics["metrics/mAP50-95(B)"]
        row = {"epoch": epoch + 1, "time": time.time() - start, "train/total_loss": running / nb, **metrics}
        results = save_dir / "results.csv"
        with results.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if epoch == 0:
                writer.writeheader()
            writer.writerow(row)
        payload = {
            "model_choice": "fasterrcnn",
            "model": {k: v.cpu() for k, v in ema.ema.state_dict().items()},
            "epoch": epoch + 1,
            "metrics": metrics,
            "train_args": settings,
            "names": data["names"],
            "dataset_provenance": dataset_provenance(dataset_yaml),
        }
        torch.save(payload, save_dir / "weights/last.pt")
        if fitness >= best:
            best = fitness
            torch.save(payload, save_dir / "weights/best.pt")
        print(json.dumps({"run": cfg.name, **row}), flush=True)
        scheduler.step()
        if stopper(epoch + 1, fitness):
            break
    print(f"Training complete: {save_dir}")


def evaluate_checkpoint(weights, data, settings, save_dir):
    import torch

    cfg, device = runtime(settings)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    if checkpoint.get("names") != data["names"]:
        raise ValueError("Trained detector class names differ from evaluation dataset")
    model = build_model(weights, cfg.imgsz, len(data["names"]) + 1, trained=True).to(device)
    loader = build_loader(data, cfg.split, cfg)
    save_dir.mkdir(parents=True, exist_ok=True)
    metrics = evaluate(model, loader, data["names"], device, save_dir)
    (save_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
