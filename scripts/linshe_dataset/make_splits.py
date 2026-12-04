#!/usr/bin/env python3
"""Generate three independent, video-aware stratified train/val/test splits."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import yaml
from filelock import FileLock

try:
    from .audit_dataset import audit
    from .common import (
        FIELDS,
        RATIOS,
        SPLITS,
        STRATEGY,
        VERSION,
        atomic_json,
        atomic_text,
        digest,
        file_hash,
        plan_independent,
        quota,
        safe_output,
        video_allocations,
    )
except ImportError:
    from audit_dataset import audit
    from common import (
        FIELDS,
        RATIOS,
        SPLITS,
        STRATEGY,
        VERSION,
        atomic_json,
        atomic_text,
        digest,
        file_hash,
        plan_independent,
        quota,
        safe_output,
        video_allocations,
    )


def linked_path(out_root: Path, row: dict, fold: int, split: str) -> str:
    """Create per-fold image/label symlinks without copying source data."""
    stem = digest(row["image_path"].encode())[:24]
    base = out_root / "datasets" / f"fold_{fold}"
    image = base / "images" / split / row["scene"] / (stem + Path(row["image_path"]).suffix.lower())
    label = base / "labels" / split / row["scene"] / (stem + ".txt")
    for source, target in ((Path(row["image_path"]), image), (Path(row["label_path"]), label)):
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink():
            if target.resolve() != source.resolve():
                raise ValueError(f"Existing symlink has a different target: {target}")
        elif target.exists():
            raise ValueError(f"Refusing to overwrite materialized file: {target}")
        else:
            target.symlink_to(source.resolve())
    return image.resolve().as_posix()


def build_fold_artifacts(out_root: Path, fold: int, rows: list[dict], report: dict, args: argparse.Namespace):
    directory = out_root / f"fold{fold}"
    directory.mkdir(parents=True, exist_ok=True)
    manifest_base = out_root / f"split_manifest_fold{fold}"
    artifacts: dict[str, str] = {
        manifest_base.with_suffix(".csv").relative_to(out_root).as_posix(): None,
        manifest_base.with_suffix(".jsonl").relative_to(out_root).as_posix(): None,
    }

    import csv
    import io

    csv_stream = io.StringIO(newline="")
    writer = csv.DictWriter(csv_stream, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    artifacts[manifest_base.with_suffix(".csv").relative_to(out_root).as_posix()] = csv_stream.getvalue()
    artifacts[manifest_base.with_suffix(".jsonl").relative_to(out_root).as_posix()] = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in rows
    )

    expected_paths = {}
    for split in SPLITS:
        subset = [row for row in rows if row["split"] == split]
        paths = [
            linked_path(out_root, row, fold, split) if args.materialize == "symlink" else row["image_path"]
            for row in subset
        ]
        expected_paths[split] = "".join(path + "\n" for path in sorted(paths))
        artifacts[(directory / f"{split}.txt").relative_to(out_root).as_posix()] = expected_paths[split]

    counts = Counter(row["split"] for row in rows)
    scene_stats = {}
    for scene in sorted({row["scene"] for row in rows}):
        local = [row for row in rows if row["scene"] == scene]
        actual = {split: sum(row["split"] == split for row in local) for split in SPLITS}
        expected = quota(len(local))
        if actual != expected:
            raise ValueError(f"fold{fold}/{scene}: expected quota {expected}, got {actual}")
        scene_stats[scene] = {
            "total": len(local),
            "expected": expected,
            "actual": actual,
            "ratios": {split: actual[split] / len(local) for split in SPLITS},
            "rounding_error_images": {split: actual[split] - len(local) * RATIOS[split] for split in SPLITS},
        }
    allocation = video_allocations(rows, fold)
    real = [row for row in allocation if not row["video_id"].startswith("__unparsed__:")]
    coverage = {
        str(count): sum(row["coverage_sets"] == count for row in real) for count in (1, 2, 3)
    }
    summary = {
        "strategy": STRATEGY,
        "strategy_version": VERSION,
        "fold": fold,
        "fold_seed": args.base_seed + fold * args.seed_stride,
        "seed_stride": args.seed_stride,
        "dataset_hash": report["dataset_hash"],
        "counts": {split: counts[split] for split in SPLITS},
        "ratios": {split: counts[split] / len(rows) for split in SPLITS},
        "rounding": report["rounding"],
        "scenes": scene_stats,
        "video_coverage_counts": coverage,
        "unparsed_counts": dict(Counter(row["split"] for row in rows if row["video_id"].startswith("__unparsed__:"))),
        "videos_not_in_all_three_sets": [row for row in real if row["coverage_sets"] < 3],
    }
    test_hash = digest(expected_paths["test"].encode())
    summary["test_hash"] = test_hash
    artifacts[(directory / f"split_summary_fold{fold}.json").relative_to(out_root).as_posix()] = json.dumps(
        summary, ensure_ascii=False, indent=2
    ) + "\n"
    allocation_fields = [
        "fold", "scene", "video_id", "n_frames", "n_test", "n_val", "n_train", "coverage_sets", "feasible", "reason"
    ]
    for name in ("video_coverage", "video_allocation"):
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=allocation_fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(allocation)
        artifacts[(directory / f"{name}_fold{fold}.csv").relative_to(out_root).as_posix()] = stream.getvalue()

    artifacts[(directory / f"test_hash_fold{fold}.txt").relative_to(out_root).as_posix()] = test_hash + "\n"
    config = {
        "path": out_root.as_posix(),
        "train": (directory / "train.txt").as_posix(),
        "val": (directory / "val.txt").as_posix(),
        "test": (directory / "test.txt").as_posix(),
        "names": report["names"],
    }
    artifacts[(directory / f"data_fold{fold}.yaml").relative_to(out_root).as_posix()] = yaml.safe_dump(
        config, allow_unicode=True, sort_keys=False
    )
    return artifacts, summary, allocation


def commit_fold(out_root: Path, fold: int, artifacts: dict[str, str], summary: dict, report: dict, args):
    directory = out_root / f"fold{fold}"
    metadata_path = directory / f"split_strategy_fold{fold}.json"
    expected_hashes = {path: digest(content.encode()) for path, content in artifacts.items()}
    lock = {
        "strategy": STRATEGY,
        "strategy_version": VERSION,
        "dataset_hash": report["dataset_hash"],
        "fold": fold,
        "fold_seed": args.base_seed + fold * args.seed_stride,
        "seed_stride": args.seed_stride,
        "unparsed_policy": args.unparsed_policy,
        "materialize": args.materialize,
        "artifact_hashes": expected_hashes,
    }
    if metadata_path.exists():
        current = json.loads(metadata_path.read_text(encoding="utf-8"))
        if current != lock:
            raise ValueError(f"fold{fold}: strategy, seed, dataset or manifest lock differs; use a new output directory")
        for relative, expected in expected_hashes.items():
            target = out_root / relative
            if not target.is_file() or file_hash(target) != expected:
                raise ValueError(f"fold{fold}: locked artifact changed or missing: {relative}")
        return
    existing = [out_root / relative for relative in artifacts if (out_root / relative).exists()]
    if existing:
        raise ValueError(f"fold{fold}: existing unverified output detected at {existing[0]}; use a new output directory")
    for relative, content in artifacts.items():
        atomic_text(out_root / relative, content)
    atomic_json(metadata_path, lock)


def run(args):
    raw_root, out_root = safe_output(args.raw_root, args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    requested = list(range(3)) if args.all_folds else [args.fold]
    with FileLock(str(out_root / ".splits.lock"), timeout=30):
        if (out_root / "fixed_test").exists():
            raise ValueError("Legacy fixed-test output detected; use a new output directory for video_aware_v3")
        for fold in requested:
            directory = out_root / f"fold{fold}"
            lock_path = directory / f"split_strategy_fold{fold}.json"
            if directory.exists() and not lock_path.is_file() and any(directory.iterdir()):
                raise ValueError(f"fold{fold}: existing unverified output detected; use a new output directory")
            if lock_path.is_file():
                lock = json.loads(lock_path.read_text(encoding="utf-8"))
                expected_seed = args.base_seed + fold * args.seed_stride
                if any((lock.get("strategy") != STRATEGY, lock.get("strategy_version") != VERSION,
                        lock.get("fold") != fold, lock.get("fold_seed") != expected_seed,
                        lock.get("seed_stride") != args.seed_stride,
                        lock.get("unparsed_policy") != args.unparsed_policy,
                        lock.get("materialize") != args.materialize)):
                    raise ValueError(f"fold{fold}: strategy or seed differs; use a new output directory")

        with tempfile.TemporaryDirectory(prefix=".audit-v3-", dir=out_root) as stage:
            report, samples = audit(
                raw_root, Path(stage), args.scene_map, args.unparsed_policy, args.base_seed, args.seed_stride
            )
            audit_markdown = (Path(stage) / "audit_report.md").read_text(encoding="utf-8")
        if report["errors"]:
            raise ValueError("Dataset audit failed: " + "; ".join(report["errors"]))
        for fold in requested:
            lock_path = out_root / f"fold{fold}" / f"split_strategy_fold{fold}.json"
            if lock_path.is_file():
                lock = json.loads(lock_path.read_text(encoding="utf-8"))
                if lock.get("dataset_hash") != report["dataset_hash"]:
                    raise ValueError(f"fold{fold}: source dataset changed; use a new output directory")
                for relative, expected_hash in lock.get("artifact_hashes", {}).items():
                    path = out_root / relative
                    if not path.is_file() or file_hash(path) != expected_hash:
                        raise ValueError(f"fold{fold}: locked artifact changed or missing: {relative}")
        atomic_json(out_root / "audit_report.json", report)
        atomic_text(out_root / "audit_report.md", audit_markdown)
        if args.materialize == "none":
            for row in samples:
                image = Path(row["image_path"])
                parts = list(image.parts)
                if "images" in parts:
                    parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
                if Path(*parts).with_suffix(".txt").resolve() != Path(row["label_path"]).resolve():
                    raise ValueError(f"YOLO cannot infer label path for {image}; select --materialize symlink")
        folds = plan_independent(samples, args.base_seed, args.seed_stride)
        for fold in requested:
            artifacts, summary, _allocation = build_fold_artifacts(out_root, fold, folds[fold], report, args)
            commit_fold(out_root, fold, artifacts, summary, report, args)
        from validate_splits import validate

        result = validate(out_root, raw_root, args.scene_map, args.unparsed_policy, args.base_seed, args.seed_stride)
        if result["errors"]:
            raise ValueError("Split validation failed: " + "; ".join(result["errors"]))
        print(json.dumps({"output": str(out_root), "folds": requested, "validation": result["status"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--scene-map")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fold", type=int, choices=(0, 1, 2), default=0)
    group.add_argument("--all-folds", action="store_true")
    parser.add_argument("--base-seed", type=int, default=20260717)
    parser.add_argument("--seed-stride", type=int, default=1)
    parser.add_argument("--split-strategy", choices=(STRATEGY,), default=STRATEGY)
    parser.add_argument("--materialize", choices=("none", "symlink"), default="none")
    parser.add_argument("--unparsed-policy", choices=("exclude", "random"), default="exclude")
    args = parser.parse_args()
    if args.seed_stride <= 0:
        parser.error("--seed-stride must be a positive integer")
    try:
        run(args)
    except (ValueError, OSError, KeyError, json.JSONDecodeError, yaml.YAMLError) as exc:
        parser.exit(1, f"Split failed: {exc}\n")


if __name__ == "__main__":
    main()
