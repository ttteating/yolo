"""Small, dependency-free experiment reports (metrics from one best validation epoch)."""

import csv
import json
import math
import time
from pathlib import Path


RESULT_HEADERS = ("实验模型", "场景", "seed", "epoch", "best_epoch", "precision", "recall", "map50", "map50-95",
           "训练耗时(s)", "参数量", "推理速度(ms/张)")
TUNING_KEYS = (
    "optimizer", "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs",
    "warmup_bias_lr", "patience", "batch", "imgsz", "workers", "deterministic",
    "amp", "cos_lr", "box", "cls", "dfl", "moe_aux_gain",
    "moe_dynamic_schedule", "moe_map_saturation_enabled",
    "mosaic", "close_mosaic", "mixup", "hsv_h", "hsv_s", "hsv_v",
    "degrees", "translate", "scale", "shear", "perspective", "flipud", "fliplr",
)
HEADERS = RESULT_HEADERS + ("run_dir", "requested_epochs", "actual_optimizer", "architecture",
                           "weights_sha256", "dataset_sha256", "model_sha256") + TUNING_KEYS
METRICS = {
    "precision": "metrics/precision(B)", "recall": "metrics/recall(B)",
    "map50": "metrics/mAP50(B)", "map50-95": "metrics/mAP50-95(B)",
}
MODELS = {"baseline": "YOLOv8n", "moe": "YOLOv8n+MoE", "moe_aux": "YOLOv8n+MoE+Aux"}
MODELS.update(paper_baseline="YOLOv12n (full pretrained)", paper_master="YOLO-Master-N (full pretrained)")
MODELS["rtdetr"] = "RT-DETR-L"
SCENES = {"day": "日间", "night": "夜晚", "mixed": "混合"}


class BestEpochRecorder:
    def __init__(self):
        self.best = None
        self.started = None
        self.elapsed = None
        self.parameters = None
        self.speed_context = None
        self.training_args = {}
        self.actual_optimizer = None

    def start(self, trainer):
        # Count the training architecture before final evaluation can fuse layers.
        self.parameters = sum(parameter.numel() for parameter in trainer.model.parameters())
        self.training_args = dict(vars(trainer.args))
        self.actual_optimizer = type(trainer.optimizer).__name__
        self.started = time.perf_counter()

    def end_epoch(self, trainer):
        # final_eval also invokes on_fit_epoch_end; exclude that extra evaluation.
        if trainer.validator.training and self.started is not None:
            self.elapsed = time.perf_counter() - self.started

    def __call__(self, trainer):
        # Match save_model's equality rule, including the latest epoch in a tie.
        if trainer.fitness != trainer.best_fitness:
            return
        values = {name: float(trainer.metrics[key]) for name, key in METRICS.items()}
        if not all(math.isfinite(value) for value in values.values()):
            return
        self.best = {"best_epoch": trainer.epoch + 1, **values}
        speed = float(trainer.validator.speed["inference"])
        self.best["推理速度(ms/张)"] = speed if math.isfinite(speed) and speed > 0 else None
        self.speed_context = {
            "device": str(trainer.device), "imgsz": trainer.args.imgsz,
            "batch": trainer.validator.dataloader.batch_size,
            "half": trainer.validator.args.quantize == 16,
            "source": "best epoch validation; model forward only; excludes preprocessing, loss and postprocessing",
        }
        if trainer.device.type == "cuda":
            import torch
            self.speed_context["device_name"] = torch.cuda.get_device_name(trainer.device)

    def save(self, trainer, config):
        if self.best is None:
            raise ValueError("No finite best-epoch metrics were recorded; no summary generated")
        destination = Path(trainer.save_dir)
        row = {
            "实验模型": MODELS[config['experiment']], "场景": SCENES[config["data"]],
            "seed": config["seed"], "epoch": trainer.epoch + 1, **self.best,
            "训练耗时(s)": self.elapsed, "参数量": self.parameters,
        }
        report = {
            "row": row, "experiment": config["experiment"], "data": config["data"],
            "requested_epochs": config["epochs"], "run_dir": str(destination.resolve()),
            "metric_source": "best epoch validation during training, selected by mAP50-95; latest tie wins",
            "metric_scale": "0-1", "epoch_base": 1,
            "speed_context": self.speed_context,
            "training_time_source": "training loop wall time including epoch validation and checkpoint saves; excludes setup and final evaluation",
            "parameter_source": "all parameters in training architecture, before fusion; all MoE experts included",
            "training_args": self.training_args,
            "actual_optimizer": self.actual_optimizer,
        }
        metadata_path = destination / "experiment.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
        report["row"] = row = report_row(report, metadata)
        (destination / "summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        write_csv(destination / "summary.csv", [row])
        print("\nBest-epoch validation summary (metrics 0-1):", flush=True)
        print_table([row])
        print(f"Summary saved: {destination / 'summary.csv'}", flush=True)
        return row


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=HEADERS)
        writer.writeheader()
        writer.writerows(rows)


def print_table(rows):
    # Keep terminal output readable; the CSV contains all tuning columns.
    columns = RESULT_HEADERS + ("optimizer", "lr0")
    print("| " + " | ".join(columns) + " |")
    print("| " + " | ".join("---" for _ in columns) + " |")
    for row in rows:
        print("| " + " | ".join(
            "N/A" if row.get(key) is None else
            f"{row[key]:.4f}" if key in METRICS else
            f"{row[key]:.3f}" if key in {"训练耗时(s)", "推理速度(ms/张)"} else str(row[key])
            for key in columns
        ) + " |", flush=True)


def report_row(report, metadata=None):
    """Read older reports without inventing measurements that were not recorded."""
    row = dict(report["row"])
    metadata = metadata or {}
    # Only use saved per-run settings, never today's experiment.yaml.
    settings = dict(metadata.get("trainer_parameters", {}))
    settings.update(report.get("training_args", {}))
    for key in TUNING_KEYS:
        if row.get(key) is None:
            row[key] = settings.get(key)
    extra = {
        "run_dir": report.get("run_dir"),
        "requested_epochs": report.get("requested_epochs"),
        "actual_optimizer": report.get("actual_optimizer"),
        "architecture": metadata.get("pretrained_mapping", {}).get("architecture"),
        **{key: metadata.get(key) for key in ("weights_sha256", "dataset_sha256", "model_sha256")},
    }
    for key, value in extra.items():
        if row.get(key) is None:
            row[key] = value
    if "场景" not in row:
        row["场景"] = SCENES.get(report.get("data"))
        row["实验模型"] = MODELS.get(report.get("experiment"), row["实验模型"])
    return {key: row.get(key) for key in HEADERS}
