"""Train RT-DETR-L and compare with one explicitly selected, completed YOLO baseline."""

import argparse
import json
import math
import os
from datetime import datetime
from pathlib import Path
import shutil
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "YOLO-Master"))

from train import DATASETS, project_path, read_yaml, sha256


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-run", required=True, help="Completed YOLOv8/YOLOv12 baseline directory")
    parser.add_argument("--weights", default="weights/rtdetr-l.pt")
    parser.add_argument("--device", default="0")
    for key in ("epochs", "batch", "workers"):
        parser.add_argument(f"--{key}", type=int)
    parser.add_argument("--lr0", type=float, default=0.0001)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output", default="runs/rtdetr", help="Parent directory for new runs")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--check-model", action="store_true", help="Check single-class transfer and forward pass, no training")
    return parser


def prepare(args):
    baseline = project_path(args.baseline_run)
    report = json.loads((baseline / "summary.json").read_text(encoding="utf-8"))
    saved = read_yaml(baseline / "args.yaml")
    if report.get("experiment") not in {"baseline", "paper_baseline"}:
        raise ValueError("Select a completed YOLO baseline, not a MoE experiment")
    if report["row"]["epoch"] != report["requested_epochs"]:
        raise ValueError("Baseline did not finish its requested epoch budget")
    for key in ("epochs", "batch", "imgsz", "seed", "workers"):
        if key not in saved or type(saved[key]) is not int:
            raise ValueError(f"Baseline args missing integer control: {key}")
    if saved["epochs"] != report["requested_epochs"] or saved["seed"] != report["row"]["seed"]:
        raise ValueError("Baseline summary and args disagree on epochs/seed")
    scene = report["data"]
    dataset = DATASETS[scene]
    spec = read_yaml(dataset)
    if spec.get("names") != {0: "deer"}:
        raise ValueError("Expected the existing single-class deer dataset")
    if "path" in spec:
        raise ValueError("Keep dataset paths relative to configs/datasets")
    for split in ("train", "val"):
        entries = spec[split] if isinstance(spec[split], list) else [spec[split]]
        for entry in entries:
            if not (dataset.parent / entry).resolve().is_dir():
                raise FileNotFoundError(f"Missing {split} images: {entry}")
    metadata_file = baseline / "experiment.json"
    metadata = json.loads(metadata_file.read_text(encoding="utf-8")) if metadata_file.is_file() else {}
    if not metadata.get("dataset_sha256"):
        raise ValueError("Baseline experiment.json must contain dataset_sha256")
    if metadata["dataset_sha256"] != sha256(dataset):
        raise ValueError("Dataset YAML differs from the saved YOLO experiment")
    # Copy experimental controls and augmentation, not YOLO-specific losses or routing options.
    keys = ("epochs", "batch", "imgsz", "workers", "seed", "lrf", "weight_decay",
            "warmup_epochs", "warmup_momentum", "cos_lr", "mosaic", "close_mosaic", "mixup",
            "copy_paste", "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale",
            "shear", "perspective", "flipud", "fliplr", "fraction", "max_det", "iou",
            "conf", "multi_scale", "rect", "nbs", "cache", "erasing", "bgr",
            "single_cls", "classes", "freeze", "warmup_bias_lr")
    settings = {key: saved[key] for key in keys if key in saved}
    for key in ("epochs", "batch", "workers"):
        if getattr(args, key) is not None:
            settings[key] = getattr(args, key)
    if settings["epochs"] <= 0 or settings["batch"] <= 0 or settings["workers"] < 0:
        raise ValueError("epochs/batch must be positive; workers must be nonnegative")
    if not math.isfinite(args.lr0) or args.lr0 <= 0:
        raise ValueError("lr0 must be finite and positive")
    if str(args.device) != "cpu" and not str(args.device).isdigit():
        raise ValueError("Use one GPU index or cpu")
    if settings["imgsz"] <= 0 or settings["seed"] < 0:
        raise ValueError("imgsz must be positive and seed nonnegative")
    if settings.get("classes") is not None or settings.get("freeze") not in (None, 0):
        raise ValueError("Class filters or frozen YOLO layer indices cannot be transferred to RT-DETR")
    if settings.get("rect"):
        raise ValueError("Baseline uses rect=True, which RT-DETR does not support")
    settings.update(data=str(dataset), device=args.device, optimizer="AdamW", lr0=args.lr0,
                    momentum=0.9, warmup_bias_lr=0.0, deterministic=False, amp=args.amp,
                    patience=0, save=True, save_period=-1, val=True, plots=True,
                    project=str(project_path(args.output)), exist_ok=False, pretrained=True,
                    moe_aux_gain=0.0, mot_aux_gain=0.0, moa_aux_gain=0.0, latent_aux_gain=0.0,
                    moe_dynamic_schedule="none", moe_map_saturation_enabled=False,
                    name=f"rtdetr_l_{scene}_seed{settings['seed']}_{datetime.now():%Y%m%d_%H%M%S_%f}")
    differences = {key: {"yolo": saved.get(key), "rtdetr": value}
                   for key, value in settings.items() if key in saved and value != saved[key]
                   and key not in {"data", "project", "name", "device"}}
    return baseline, report, metadata, dataset, settings, differences


def main():
    args = build_parser().parse_args()
    baseline, baseline_report, baseline_meta, dataset, settings, differences = prepare(args)
    plan = {"baseline": str(baseline), "weights": str(project_path(args.weights)),
            "training": settings, "differences_from_yolo": differences,
            "scope": "Model comparison, not an isolated Transformer ablation; different parameter counts, pretrained models and native losses",
            "dataset_check": "YAML hash only; keep the original images, labels and split unchanged",
            "numerics": "AMP off by default for RT-DETR matching stability; deterministic=False for grid_sample; seed retained",
            "learning_rate": "1e-4 is an explicit RT-DETR trial setting, not a tuned optimum or matched YOLO optimizer ablation"}
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if args.dry_run:
        return
    weights = project_path(args.weights)
    if weights.name != "rtdetr-l.pt" or not weights.is_file():
        raise FileNotFoundError("Place the official rtdetr-l.pt checkpoint in weights/ (or pass --weights)")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "Ultralytics"))
    import torch
    from ultralytics import RTDETR
    from ultralytics.models.rtdetr.train import RTDETRTrainer
    from ultralytics.cfg import get_cfg
    from ultralytics.utils.torch_utils import init_seeds
    from experiment_results import BestEpochRecorder, MODELS, report_row, write_csv, print_table

    if not args.check_model and args.device != "cpu" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Run on the GPU server; CPU is suitable only for a short flow check")
    model = RTDETR(str(weights))
    if type(model.model.model[-1]).__name__ != "RTDETRDecoder":
        raise ValueError("Checkpoint is not an RT-DETR detector")
    get_cfg(overrides=settings)
    if args.check_model:
        init_seeds(settings["seed"], deterministic=False)
        builder = object.__new__(RTDETRTrainer)
        builder.data = {"nc": 1, "channels": 3}
        checked = builder.get_model(cfg=model.model.yaml, weights=model.model, verbose=False)
        if checked.model[-1].nc != 1:
            raise ValueError("Failed to adapt decoder to one deer class")
        checked.eval()
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        with torch.no_grad():
            prediction = checked(torch.zeros(1, 3, 640, 640))[0]
        if not torch.isfinite(prediction).all():
            raise ValueError("RT-DETR forward check produced NaN/Inf")
        print(json.dumps({"status": "checked", "nc": 1, "prediction_shape": list(prediction.shape),
                          "parameters": sum(p.numel() for p in checked.parameters()),
                          "note": "CPU synthetic input; no accuracy evaluation"}, indent=2))
        return
    weight_hash = sha256(weights)
    recorder = BestEpochRecorder()
    MODELS["rtdetr"] = "RT-DETR-L"

    def record_run(trainer):
        destination = Path(trainer.save_dir)
        record = {**plan, "experiment": "rtdetr", "data_choice": baseline_report["data"],
                  "weights_sha256": weight_hash, "dataset_sha256": sha256(dataset),
                  "source_sha256": {name: sha256(ROOT / "scripts" / name) for name in
                                    ("train_rtdetr.py", "experiment_results.py")},
                  "trainer_parameters": vars(trainer.args),
                  "pretrained_mapping": {"architecture": "rtdetr-l"}}
        (destination / "experiment.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        shutil.copyfile(dataset, destination / "dataset_source.yaml")
        (destination / "model_source.yaml").write_text(
            yaml.safe_dump(trainer.model.yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")
        # Preserve the comparison evidence even when original server directories later move.
        shutil.copyfile(baseline / "summary.json", destination / "yolo_summary_source.json")
        shutil.copyfile(baseline / "args.yaml", destination / "yolo_args_source.yaml")
        init_seeds(settings["seed"], deterministic=False)

    model.add_callback("on_train_start", record_run)
    model.add_callback("on_train_start", recorder.start)
    model.add_callback("on_model_save", recorder)
    model.add_callback("on_fit_epoch_end", recorder.end_epoch)
    model.train(**settings)
    config = {"experiment": "rtdetr", "data": baseline_report["data"],
              "epochs": settings["epochs"], "seed": settings["seed"]}
    rtdetr_row = recorder.save(model.trainer, config)
    yolo_row = report_row(baseline_report, baseline_meta)
    yolo_row["run_dir"] = str(baseline)
    rows = [yolo_row, rtdetr_row]
    destination = Path(model.trainer.save_dir)
    write_csv(destination / "comparison.csv", rows)
    delta = {key: rtdetr_row[key] - yolo_row[key]
             for key in ("precision", "recall", "map50", "map50-95")}
    comparison = {"rows": rows, "metric_delta_rtdetr_minus_yolo": delta,
                  "differences_from_yolo": differences,
                  "same_epoch_budget": (rtdetr_row["requested_epochs"] == yolo_row["requested_epochs"]
                                        and rtdetr_row["epoch"] == yolo_row["epoch"]),
                  "speed_contexts": {"yolo": baseline_report.get("speed_context"),
                                     "rtdetr": recorder.speed_context},
                  "note": "Metrics are validation results, not independent test performance. Compare speed only with matching hardware, batch, precision and preprocessing; native model pipelines differ."}
    (destination / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    print_table(rows)
    print(f"Comparison saved: {destination / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
