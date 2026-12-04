#!/usr/bin/env python3
"""Evaluate the six runs3 YOLO-Master checkpoints on their matching local test splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
import traceback
from pathlib import Path, PurePosixPath

import yaml

from common import image_label_path, load_local_ultralytics, sha256


RUN_PATTERN = re.compile(r"compare_master_split(42|88|123)_train(2026|2027)")
SPLITS = ("train", "val", "test")


def mapped_images(list_path: Path, server_root: str, local_root: Path) -> list[str]:
    server_prefix = PurePosixPath(server_root)
    result = []
    for line_number, raw_line in enumerate(list_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        value = raw_line.strip()
        if not value:
            continue
        source_path = PurePosixPath(value.replace("\\", "/"))
        try:
            relative = source_path.relative_to(server_prefix)
        except ValueError as exc:
            raise ValueError(f"{list_path}:{line_number} is outside server data root {server_root}: {value}") from exc
        target = local_root.joinpath(*relative.parts).resolve()
        if local_root.resolve() not in target.parents or not target.is_file():
            raise FileNotFoundError(f"Mapped test/split image is missing or outside local data root: {target}")
        label = image_label_path(target)
        if not label.is_file():
            raise FileNotFoundError(f"YOLO TXT label is missing for {target}: {label}")
        result.append(target.as_posix())
    if not result or len(result) != len(set(result)):
        raise ValueError(f"Empty or duplicate image list: {list_path}")
    return result


def rebase_seed(seed: int, splits_root: Path, server_root: str, local_root: Path, output_root: Path):
    seed_source = splits_root / f"seed_{seed}"
    seed_output = output_root / "rebased" / f"seed_{seed}"
    seed_output.mkdir(parents=True, exist_ok=True)
    hashes, counts, mapped_hashes = {}, {}, {}
    for split in SPLITS:
        source = seed_source / f"{split}_images.txt"
        if not source.is_file():
            raise FileNotFoundError(source)
        source_hash = sha256(source)
        paths = mapped_images(source, server_root, local_root)
        target = seed_output / f"{split}.txt"
        content = "".join(path + "\n" for path in paths)
        target.write_text(content, encoding="utf-8", newline="\n")
        hashes[split] = source_hash
        counts[split] = len(paths)
        mapped_hashes[split] = sha256(target)
    return seed_output, hashes, counts, mapped_hashes


def discover_runs(runs_dir: Path):
    runs = []
    for directory in sorted(runs_dir.iterdir()):
        match = RUN_PATTERN.fullmatch(directory.name)
        if not match or not directory.is_dir():
            continue
        split_seed, train_seed = map(int, match.groups())
        weights = directory / "weights" / "best.pt"
        manifest_path = directory / "run_manifest.json"
        if not weights.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(f"Run is missing best.pt or run_manifest.json: {directory}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("model_choice") != "master" or manifest.get("fold") != f"seed_{split_seed}":
            raise ValueError(f"Run manifest does not match run name: {directory.name}")
        if manifest.get("train_args", {}).get("seed") != train_seed:
            raise ValueError(f"Training seed mismatch in run manifest: {directory.name}")
        runs.append({
            "run": directory.name,
            "split_seed": split_seed,
            "train_seed": train_seed,
            "weights": weights,
            "manifest": manifest,
        })
    expected = {(split_seed, train_seed) for split_seed in (42, 88, 123) for train_seed in (2026, 2027)}
    found = {(run["split_seed"], run["train_seed"]) for run in runs}
    if found != expected or len(runs) != len(expected):
        raise ValueError(f"Expected the six split/seed runs {sorted(expected)}, found {sorted(found)}")
    return runs


def write_report(output_root: Path, records: list[dict]):
    report_path = output_root / "evaluation_report.md"
    lines = [
        "# runs3 test evaluation",
        "",
        "Each checkpoint was evaluated on the test list matching its split seed. The two training seeds for a split share that split's test set.",
        "",
        "| Run | Split seed | Train seed | Images | mAP50-95 | mAP50 | Precision | Recall | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for record in records:
        if record.get("ok"):
            lines.append(
                f"| {record['run']} | {record['split_seed']} | {record['train_seed']} | {record['test_images']} | "
                f"{record['test_map5095']:.6f} | {record['test_map50']:.6f} | {record['precision']:.6f} | "
                f"{record['recall']:.6f} | ok |"
            )
        else:
            lines.append(
                f"| {record['run']} | {record['split_seed']} | {record['train_seed']} | - | - | - | - | - | "
                f"{record.get('error', 'failed')} |"
            )
    lines.extend(["", "## Test list hashes", ""])
    for seed, item in sorted(records[0].get("split_sources", {}).items()) if records else []:
        lines.append(f"- seed_{seed}: source SHA-256 `{item['source_test_sha256']}`, images {item['test_images']}")
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--splits-root", type=Path, required=True)
    parser.add_argument("--server-raw-root", default="/root/autodl-tmp/data")
    parser.add_argument("--local-raw-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=960)
    args = parser.parse_args()

    runs_dir = args.runs_dir.resolve()
    splits_root = args.splits_root.resolve()
    local_root = args.local_raw_root.resolve()
    output_root = args.output_dir.resolve()
    if not runs_dir.is_dir() or not splits_root.is_dir() or not local_root.is_dir():
        parser.error("runs-dir, splits-root and local-raw-root must all exist")
    if output_root.exists():
        parser.error(f"Refusing to reuse existing output directory: {output_root}")
    if output_root == local_root or local_root in output_root.parents or output_root in local_root.parents:
        parser.error("Evaluation output and original data directories must be disjoint")

    runs = discover_runs(runs_dir)
    output_root.mkdir(parents=True)
    rebased = {}
    split_sources = {}
    for split_seed in (42, 88, 123):
        seed_output, hashes, counts, mapped_hashes = rebase_seed(
            split_seed, splits_root, args.server_raw_root, local_root, output_root
        )
        rebased[split_seed] = seed_output
        split_sources[split_seed] = {
            "source_hashes": hashes,
            "mapped_hashes": mapped_hashes,
            "counts": counts,
        }
    for run in runs:
        actual = split_sources[run["split_seed"]]["source_hashes"]
        if run["manifest"].get("split_hashes") != actual:
            raise ValueError(f"Split-list hashes do not match training provenance: {run['run']}")

    # Import the repository checkout explicitly, then keep validation's label-cache pool serial on Windows.
    load_local_ultralytics()
    import torch
    import ultralytics.data.dataset as dataset_module
    from ultralytics import YOLO

    class SequentialPool:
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
    results_path = output_root / "results.jsonl"
    records = []
    for run in runs:
        started = time.time()
        record = {
            "run": run["run"],
            "split_seed": run["split_seed"],
            "train_seed": run["train_seed"],
            "weights": str(run["weights"]),
            "weights_sha256": sha256(run["weights"]),
            "source_split_hashes": run["manifest"]["split_hashes"],
            "rebased_test_sha256": split_sources[run["split_seed"]]["mapped_hashes"]["test"],
            "test_images": split_sources[run["split_seed"]]["counts"]["test"],
        }
        model = None
        try:
            model = YOLO(str(run["weights"]), task="detect")
            names = getattr(model, "names", None)
            if isinstance(names, list):
                names = {index: name for index, name in enumerate(names)}
            if not isinstance(names, dict) or not names:
                raise ValueError(f"Could not read class names from checkpoint: {run['weights']}")
            names = {int(key): str(value) for key, value in names.items()}
            seed_output = rebased[run["split_seed"]]
            data_yaml = seed_output / f"data_seed_{run['split_seed']}.yaml"
            config = {
                "path": local_root.as_posix(),
                "train": (seed_output / "train.txt").as_posix(),
                "val": (seed_output / "val.txt").as_posix(),
                "test": (seed_output / "test.txt").as_posix(),
                "names": names,
            }
            data_yaml.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
            metrics = model.val(
                data=str(data_yaml),
                split="test",
                device=args.device,
                batch=args.batch,
                imgsz=args.imgsz,
                workers=0,
                project=str(output_root / "metrics"),
                name=run["run"],
                exist_ok=True,
                plots=True,
            )
            record.update({
                "ok": True,
                "data_yaml": str(data_yaml),
                "test_map5095": float(metrics.box.map),
                "test_map50": float(metrics.box.map50),
                "precision": float(metrics.box.mp),
                "recall": float(metrics.box.mr),
                "speed_ms": {key: round(float(value), 2) for key, value in getattr(metrics, "speed", {}).items()},
            })
            del model
            model = None
            torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            record.update({"ok": False, "error": f"{type(exc).__name__}: {exc}",
                           "traceback": traceback.format_exc()[-2000:]})
        record["elapsed_s"] = round(time.time() - started, 1)
        record["split_sources"] = {
            str(seed): {
                "source_test_sha256": source["source_hashes"]["test"],
                "test_images": source["counts"]["test"],
            }
            for seed, source in split_sources.items()
        }
        records.append(record)
        with results_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        if model is not None:
            del model
            torch.cuda.empty_cache()
        print(f"[{len(records)}/{len(runs)}] {run['run']}: "
              f"{'mAP50-95={:.4f}'.format(record['test_map5095']) if record.get('ok') else record['error']}",
              flush=True)

    write_report(output_root, records)
    failed = [record["run"] for record in records if not record.get("ok")]
    print(json.dumps({"output": str(output_root), "completed": len(records), "failed": failed}))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
