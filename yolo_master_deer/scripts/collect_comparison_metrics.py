"""Collect YOLO-Master vs YOLOv8n deer comparison metrics into a JSON summary."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

RUNS = Path(r"D:\program\yolo-master\yolo_master_deer\runs")
LOGS = RUNS / "test_logs"
OUT = Path(__file__).with_name("metrics_summary.json")

MODEL_LABEL = {"master": "YOLO-Master-EsMoE-N", "yolov8n": "YOLOv8n"}


def parse_args_yaml(path: Path) -> dict:
    """Minimal top-level scalar parser for Ultralytics args.yaml (no PyYAML needed)."""
    data = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line.startswith(" ") or line.startswith("#") or ":" not in line:
            continue
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if not value:
            continue
        if value.lower() in ("true", "false"):
            data[key] = value.lower() == "true"
            continue
        try:
            data[key] = float(value) if any(c in value for c in ".eE") else int(value)
        except ValueError:
            data[key] = value.strip("'\"")
    return data


def read_results(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = []
        for raw in reader:
            row = {}
            for key, value in raw.items():
                if key is None:
                    continue
                key = key.strip()
                value = (value or "").strip()
                if not value:
                    continue
                try:
                    row[key] = float(value)
                except ValueError:
                    row[key] = value
            rows.append(row)
    return rows


def pick(row: dict, *names, default=None):
    for name in names:
        if name in row:
            return row[name]
    return default


def read_text_auto(path: Path) -> str:
    """Decode a text file by BOM first (these logs are UTF-16LE from PowerShell redirection)."""
    raw = path.read_bytes()
    if raw.startswith(b"\xff\xfe"):
        return raw.decode("utf-16-le")
    if raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16-be")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp936", errors="replace")


def parse_log(path: Path) -> dict:
    text = read_text_auto(path)
    info = {}
    summary = re.search(
        r"^\S.*?summary(?:\s*\(fused\))?: ([\d,]+) layers, ([\d,]+) parameters, \d+ gradients, ([\d.]+) GFLOPs",
        text,
        re.M,
    )
    if summary:
        info["layers"] = int(summary.group(1).replace(",", ""))
        info["params"] = int(summary.group(2).replace(",", ""))
        info["gflops"] = float(summary.group(3))
    m5095 = re.search(r"^test mAP50-95: ([\d.]+)", text, re.M)
    m50 = re.search(r"^test mAP50: ([\d.]+)", text, re.M)
    if m5095:
        info["test_map5095"] = float(m5095.group(1))
    if m50:
        info["test_map50"] = float(m50.group(1))
    # final per-class aggregate line: "all  <images> <instances>  P  R  mAP50  mAP50-95"
    agg = re.findall(r"^\s+all\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", text, re.M)
    if agg:
        last = agg[-1]
        info["test_images"] = int(last[0])
        info["test_instances"] = int(last[1])
        info["test_precision"] = float(last[2])
        info["test_recall"] = float(last[3])
        info["test_map50_agg"] = float(last[4])
        info["test_map5095_agg"] = float(last[5])
    info["gpu"] = (re.search(r"CUDA:0 \((.*?)\)", text) or [None, None])[1] if "CUDA:0 (" in text else None
    info["ultralytics"] = (re.search(r"Ultralytics ([\d.]+)", text) or [None, None])[1] if "Ultralytics " in text else None
    return info


def main() -> None:
    run_dirs = sorted(p for p in RUNS.iterdir() if p.is_dir() and p.name.startswith("compare_"))
    records = []
    for run_dir in run_dirs:
        name = run_dir.name
        match = re.match(r"compare_(master|yolov8n)_(day|night|mixed)_seed(\d+)", name)
        if not match:
            print(f"skip {name}")
            continue
        model_key, scene, seed = match.group(1), match.group(2), int(match.group(3))
        rows = read_results(run_dir / "results.csv")
        if not rows:
            print(f"empty results.csv: {name}")
            continue
        manifest_path = run_dir / "run_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            train_args = dict(manifest.get("train_args", {}))
            manifest_info = {
                "architecture": manifest.get("architecture"),
                "dataset": manifest.get("dataset"),
                "checkpoint": manifest.get("checkpoint"),
                "validation_dispatch": manifest.get("validation_dispatch"),
                "source": "run_manifest.json",
            }
        else:
            train_args = parse_args_yaml(run_dir / "args.yaml")
            manifest_info = {
                "architecture": None,
                "dataset": train_args.get("data"),
                "checkpoint": train_args.get("model"),
                "validation_dispatch": None,
                "source": "args.yaml (run_manifest.json 缺失)",
            }
        log = LOGS / f"{name}.log"
        log_info = parse_log(log) if log.is_file() else {}

        epoch_rows = []
        for row in rows:
            fitness = 0.1 * float(row.get("metrics/mAP50-95(B)", 0)) + 0.9 * float(row.get("metrics/mAP50(B)", 0))
            epoch_rows.append(
                {
                    "epoch": int(float(row.get("epoch", 0))) + 1,
                    "time": float(row.get("time", 0)),
                    "precision": float(row.get("metrics/precision(B)", 0)),
                    "recall": float(row.get("metrics/recall(B)", 0)),
                    "map50": float(row.get("metrics/mAP50(B)", 0)),
                    "map5095": float(row.get("metrics/mAP50-95(B)", 0)),
                    "train_box": float(row.get("train/box_loss", 0)),
                    "train_cls": float(row.get("train/cls_loss", 0)),
                    "train_dfl": float(row.get("train/dfl_loss", 0)),
                    "train_moe": float(row.get("train/mixture_aux_loss", 0)),
                    "val_box": float(row.get("val/box_loss", 0)),
                    "val_cls": float(row.get("val/cls_loss", 0)),
                    "val_dfl": float(row.get("val/dfl_loss", 0)),
                    "val_moe": float(row.get("val/mixture_aux_loss", 0)),
                    "fitness": fitness,
                }
            )

        best = max(epoch_rows, key=lambda r: (r["map5095"], r["map50"]))
        best_fit = max(epoch_rows, key=lambda r: r["fitness"])
        last = epoch_rows[-1]

        records.append(
            {
                "run": name,
                "model_key": model_key,
                "model": MODEL_LABEL[model_key],
                "scene": scene,
                "seed": seed,
                "epochs_planned": train_args.get("epochs"),
                "epochs_run": len(epoch_rows),
                "patience": train_args.get("patience"),
                "imgsz": train_args.get("imgsz"),
                "batch": train_args.get("batch"),
                "optimizer": train_args.get("optimizer"),
                "lr0": train_args.get("lr0"),
                "weight_decay": train_args.get("weight_decay"),
                "moe_aux_gain": train_args.get("moe_aux_gain"),
                "dfl": train_args.get("dfl"),
                "validation_dispatch": manifest_info["validation_dispatch"],
                "architecture": manifest_info["architecture"],
                "dataset": manifest_info["dataset"],
                "checkpoint": manifest_info["checkpoint"],
                "manifest_source": manifest_info["source"],
                "best_epoch": best["epoch"],
                "best_map5095": best["map5095"],
                "best_map50": best["map50"],
                "best_precision": best["precision"],
                "best_recall": best["recall"],
                "fitness_epoch": best_fit["epoch"],
                "fitness_map5095": best_fit["map5095"],
                "fitness_map50": best_fit["map50"],
                "fitness_precision": best_fit["precision"],
                "fitness_recall": best_fit["recall"],
                "last_epoch": last["epoch"],
                "last_map5095": last["map5095"],
                "last_map50": last["map50"],
                "last_precision": last["precision"],
                "last_recall": last["recall"],
                "train_seconds": last["time"],
                "train_minutes": last["time"] / 60.0,
                "params": log_info.get("params"),
                "gflops": log_info.get("gflops"),
                "layers": log_info.get("layers"),
                "test_map5095": log_info.get("test_map5095"),
                "test_map50": log_info.get("test_map50"),
                "test_precision": log_info.get("test_precision"),
                "test_recall": log_info.get("test_recall"),
                "test_images": log_info.get("test_images"),
                "test_instances": log_info.get("test_instances"),
                "gpu": log_info.get("gpu"),
                "ultralytics": log_info.get("ultralytics"),
                "curve": epoch_rows,
            }
        )

    OUT.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT} with {len(records)} runs")
    for rec in records:
        print(
            f"{rec['run']:<32} ep={rec['epochs_run']:>2} bestEp={rec['best_epoch']:>2} "
            f"m50-95={rec['best_map5095']:.4f} m50={rec['best_map50']:.4f} "
            f"P={rec['best_precision']:.3f} R={rec['best_recall']:.3f} "
            f"test5095={rec['test_map5095']} test50={rec['test_map50']} min={rec['train_minutes']:.1f} "
            f"params={rec['params']} gflops={rec['gflops']}"
        )


if __name__ == "__main__":
    main()
