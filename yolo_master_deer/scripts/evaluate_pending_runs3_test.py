#!/usr/bin/env python3
"""Evaluate runs3 checkpoints missing test metrics using splits_v4/splits_txt."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import traceback
from pathlib import Path, PurePosixPath

import yaml

from common import image_label_path, load_local_ultralytics

RUN_RE = re.compile(
    r"compare_(master|yolo26n|yolov8n|yolo11n|v8n_moe_matrix_moe_aux0_lr1)"
    r"_split(42|88|123)_train(88|2026|2027)"
)
MODEL_ALIASES = {"v8n_moe_matrix_moe_aux0_lr1": "yolov8n_moe"}
SPLITS = ("train", "val", "test")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def map_split(list_path: Path, server_root: str, local_root: Path) -> tuple[list[str], str]:
    prefix = PurePosixPath(server_root)
    mapped = []
    for line_number, line in enumerate(list_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        value = line.strip()
        if not value:
            continue
        source = PurePosixPath(value.replace("\\", "/"))
        try:
            relative = source.relative_to(prefix)
        except ValueError as exc:
            raise ValueError(f"{list_path}:{line_number} is outside {server_root}: {value}") from exc
        target = local_root.joinpath(*relative.parts).resolve()
        if local_root.resolve() not in target.parents or not target.is_file():
            raise FileNotFoundError(f"Missing mapped image or path escape: {target}")
        label = image_label_path(target)
        if not label.is_file():
            raise FileNotFoundError(f"Missing YOLO label for {target}: {label}")
        mapped.append(target.as_posix())
    if not mapped or len(mapped) != len(set(mapped)):
        raise ValueError(f"Empty or duplicate split list: {list_path}")
    return mapped, sha256(list_path)


def successful_prior_runs(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    completed = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("ok"):
            completed.add(record["run"])
    return completed


def discover(runs_dir: Path, completed: set[str]):
    runs = []
    for directory in sorted(runs_dir.iterdir()):
        match = RUN_RE.fullmatch(directory.name)
        if not match or not directory.is_dir() or directory.name in completed:
            continue
        model_token, split_seed, train_seed = match.groups()
        model_name = MODEL_ALIASES.get(model_token, model_token)
        weights = directory / "weights" / "best.pt"
        manifest_path = directory / "run_manifest.json"
        if not weights.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(f"Run lacks best.pt/run_manifest.json: {directory}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("model_choice") != model_name
            or manifest.get("fold") != f"seed_{split_seed}"
            or str(manifest.get("train_args", {}).get("seed")) != train_seed
        ):
            raise ValueError(f"Run name and run_manifest disagree: {directory.name}")
        runs.append({
            "run": directory.name,
            "model": model_name,
            "split_seed": int(split_seed),
            "train_seed": int(train_seed),
            "weights": weights,
            "manifest": manifest,
        })
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--splits-root", type=Path, required=True)
    parser.add_argument("--local-raw-root", type=Path, required=True)
    parser.add_argument("--existing-results", type=Path, required=True)
    parser.add_argument("--existing-metrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--server-raw-root", default="/root/autodl-tmp/data")
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--only", action="append", default=None)
    parser.add_argument(
        "--allow-split-change",
        action="store_true",
        help="Evaluate against the supplied split lists even when training manifest hashes differ",
    )
    args = parser.parse_args()

    runs_dir, splits_root = args.runs_dir.resolve(), args.splits_root.resolve()
    local_root, output = args.local_raw_root.resolve(), args.output_dir.resolve()
    if not runs_dir.is_dir() or not splits_root.is_dir() or not local_root.is_dir():
        parser.error("runs-dir, splits-root and local-raw-root must exist")
    if output == local_root or local_root in output.parents or output in local_root.parents:
        parser.error("Evaluation output must be separate from original data")
    if args.batch <= 0 or args.imgsz <= 0:
        parser.error("--batch and --imgsz must be positive")

    completed = successful_prior_runs(args.existing_results)
    if args.existing_metrics.is_dir():
        for metric_dir in args.existing_metrics.iterdir():
            if metric_dir.is_dir() and any(metric_dir.glob("confusion_matrix*.png")):
                completed.add(metric_dir.name)
    all_matching = [
        d.name for d in runs_dir.iterdir()
        if RUN_RE.fullmatch(d.name) and (d / "weights" / "best.pt").is_file()
    ]
    pending = discover(runs_dir, completed)
    if args.only:
        requested = set(args.only)
        missing = requested - {item["run"] for item in pending}
        if missing:
            raise ValueError(f"Requested runs are absent or already evaluated: {sorted(missing)}")
        pending = [item for item in pending if item["run"] in requested]
    if not pending:
        print(json.dumps({"pending": 0, "completed_before_run": len(completed)}))
        return

    output.mkdir(parents=True, exist_ok=True)
    split_data = {}
    rebased_root = output / "rebased"
    for seed in (42, 88, 123):
        seed_dir = splits_root / f"seed_{seed}"
        if not seed_dir.is_dir():
            raise FileNotFoundError(seed_dir)
        split_data[seed] = {}
        target_dir = rebased_root / f"seed_{seed}"
        target_dir.mkdir(parents=True, exist_ok=True)
        for split in SPLITS:
            source_file = seed_dir / f"{split}_images.txt"
            paths, source_hash = map_split(source_file, args.server_raw_root, local_root)
            expected_hash = next(
                (item["manifest"].get("split_hashes", {}).get(split)
                 for item in pending if item["split_seed"] == seed),
                None,
            )
            if expected_hash and expected_hash != source_hash and not args.allow_split_change:
                raise ValueError(f"Split hash mismatch for {source_file}: {source_hash} != {expected_hash}")
            target_file = target_dir / f"{split}.txt"
            target_file.write_text("".join(path + "\n" for path in paths), encoding="utf-8", newline="\n")
            split_data[seed][split] = {
                "list": target_file,
                "source_sha256": source_hash,
                "mapped_sha256": sha256(target_file),
                "count": len(paths),
            }

    os.environ.setdefault("YOLO_CONFIG_DIR", str((output / "runtime_config").resolve()))
    load_local_ultralytics()
    import torch
    import ultralytics.data.dataset as dataset_module
    from ultralytics import YOLO

    class SequentialPool:
        """Keep label-cache creation serial and reliable on Windows."""

        def __init__(self, *_args, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        @staticmethod
        def imap(iterable=None, *, func=None):
            return map(func, iterable)

    dataset_module.ThreadPool = SequentialPool
    results_path = output / "results.jsonl"
    already_done_here = successful_prior_runs(results_path)
    pending = [item for item in pending if item["run"] not in already_done_here]
    records = []
    print(
        f"Found {len(all_matching)} matching checkpoints; {len(completed)} already evaluated; "
        f"{len(pending)} to run.",
        flush=True,
    )

    for index, item in enumerate(pending, 1):
        started = time.time()
        seed = item["split_seed"]
        record = {
            "run": item["run"],
            "model": item["model"],
            "split_seed": seed,
            "train_seed": item["train_seed"],
            "weights": str(item["weights"].resolve()),
            "weights_sha256": sha256(item["weights"]),
            "source_split_hashes": item["manifest"]["split_hashes"],
            "evaluated_split_hashes": {
                split: split_data[seed][split]["source_sha256"] for split in SPLITS
            },
            "split_hashes_match_training": all(
                item["manifest"].get("split_hashes", {}).get(split) == split_data[seed][split]["source_sha256"]
                for split in SPLITS
            ),
            "source_test_sha256": split_data[seed]["test"]["source_sha256"],
            "mapped_test_sha256": split_data[seed]["test"]["mapped_sha256"],
            "test_images": split_data[seed]["test"]["count"],
        }
        model = None
        try:
            model = YOLO(str(item["weights"]), task="detect")
            names = getattr(model, "names", None)
            if isinstance(names, list):
                names = {idx: name for idx, name in enumerate(names)}
            if not isinstance(names, dict) or not names:
                raise ValueError(f"Could not infer class names from checkpoint: {item['weights']}")
            config = {
                "path": local_root.as_posix(),
                **{split: split_data[seed][split]["list"].as_posix() for split in SPLITS},
                "names": {int(key): str(value) for key, value in names.items()},
            }
            yaml_path = rebased_root / f"seed_{seed}" / f"data_seed_{seed}.yaml"
            yaml_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
            metrics = model.val(
                data=str(yaml_path),
                split="test",
                device=args.device,
                batch=args.batch,
                imgsz=args.imgsz,
                workers=0,
                project=str(output / "metrics"),
                name=item["run"],
                exist_ok=False,
                plots=True,
            )
            record.update({
                "ok": True,
                "data_yaml": str(yaml_path),
                "test_map5095": float(metrics.box.map),
                "test_map50": float(metrics.box.map50),
                "precision": float(metrics.box.mp),
                "recall": float(metrics.box.mr),
                "speed_ms": {key: round(float(value), 2) for key, value in getattr(metrics, "speed", {}).items()},
            })
        except Exception as exc:
            record.update({
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-2500:],
            })
        record["elapsed_s"] = round(time.time() - started, 1)
        records.append(record)
        with results_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        if model is not None:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        status = f"mAP50-95={record['test_map5095']:.4f}" if record.get("ok") else record["error"]
        print(f"[{index}/{len(pending)}] {item['run']}: {status}", flush=True)

    report = [
        "# Pending runs3 test evaluation", "",
        "Evaluation source: splits_v4/splits_txt; test paths mapped from server raw root to local raw root.", "",
        "| Run | Split | Train seed | Test images | mAP50-95 | mAP50 | Precision | Recall | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for record in records:
        if record.get("ok"):
            report.append(
                f"| {record['run']} | {record['split_seed']} | {record['train_seed']} | {record['test_images']} | "
                f"{record['test_map5095']:.6f} | {record['test_map50']:.6f} | {record['precision']:.6f} | "
                f"{record['recall']:.6f} | ok |"
            )
        else:
            report.append(
                f"| {record['run']} | {record['split_seed']} | {record['train_seed']} | {record['test_images']} | "
                f"- | - | - | - | {record.get('error', 'failed')} |"
            )
    (output / "evaluation_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    failed = [record["run"] for record in records if not record.get("ok")]
    print(json.dumps({"output": str(output), "attempted": len(records), "failed": failed}, ensure_ascii=False), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
