#!/usr/bin/env python3
"""Validate independent three-fold video-aware stratified splits."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import yaml

try:
    from .audit_dataset import audit
    from .common import FIELDS, RATIOS, SPLITS, STRATEGY, VERSION, atomic_json, atomic_text, digest, file_hash, plan_independent, quota, safe_output, video_allocations
except ImportError:
    from audit_dataset import audit
    from common import FIELDS, RATIOS, SPLITS, STRATEGY, VERSION, atomic_json, atomic_text, digest, file_hash, plan_independent, quota, safe_output, video_allocations


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def jaccard(left, right):
    union = left | right
    return {"intersection": len(left & right), "jaccard": len(left & right) / len(union) if union else 1.0,
            "overlap_rate_left": len(left & right) / len(left) if left else None,
            "overlap_rate_right": len(left & right) / len(right) if right else None}


def csv_matches(path, rows, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        actual = list(csv.DictReader(stream))
    expected = [{field: str(row[field]) for field in fields} for row in rows]
    return actual == expected


def validate(out_root, raw_root=None, scene_map=None, unparsed_policy=None, base_seed=None, seed_stride=None):
    out_root = out_root.resolve()
    errors, warnings, folds, stats = [], [], {}, {}
    result = {"strategy": STRATEGY, "strategy_version": VERSION, "errors": errors, "warnings": warnings,
              "folds": stats, "pairwise": {}, "training_commands": []}

    def check(condition, message):
        if not condition:
            errors.append(message)

    try:
        audit_path = out_root / "audit_report.json"
        audit_initial = json.loads(audit_path.read_text(encoding="utf-8"))
        raw_root = (raw_root or Path(audit_initial["raw_root"])).resolve()
        safe_output(raw_root, out_root)
        base_seed = audit_initial["base_seed"] if base_seed is None else base_seed
        seed_stride = audit_initial["seed_stride"] if seed_stride is None else seed_stride
        policy = unparsed_policy or audit_initial["unparsed_policy"]
        if scene_map is None:
            scene_map = ",".join(
                f"{scene['scene']}={Path(scene['actual_directory']).relative_to(raw_root).as_posix()}"
                for scene in audit_initial["scenes"]
            )
        report, samples = audit(
            raw_root, out_root / "validation_source_audit", scene_map, policy, base_seed, seed_stride
        )
        check(not report["errors"], "Source audit errors: " + "; ".join(report["errors"]))
        check(report["dataset_hash"] == audit_initial["dataset_hash"], "Source dataset content changed")
        check(policy == audit_initial["unparsed_policy"], "Unparsed filename policy changed")
        check(json.loads(json.dumps(report["names"])) == audit_initial["names"], "Inferred class names changed")
        totals = Counter(row["scene"] for row in samples)
        expected_folds = plan_independent(samples, base_seed, seed_stride)
        universe = {row["image_path"]: row for row in samples}

        for fold in range(3):
            manifest_path = out_root / f"split_manifest_fold{fold}.jsonl"
            if not manifest_path.exists():
                continue
            rows = read_jsonl(manifest_path)
            folds[fold] = rows
            directory = out_root / f"fold{fold}"
            lock_path = directory / f"split_strategy_fold{fold}.json"
            check(lock_path.is_file(), f"fold{fold}: strategy/seed/hash lock missing")
            if lock_path.is_file():
                lock = json.loads(lock_path.read_text(encoding="utf-8"))
                check(lock.get("strategy") == STRATEGY and lock.get("strategy_version") == VERSION,
                      f"fold{fold}: strategy version mismatch")
                check(lock.get("fold_seed") == base_seed + fold * seed_stride, f"fold{fold}: seed mismatch")
                check(lock.get("dataset_hash") == report["dataset_hash"], f"fold{fold}: dataset lock mismatch")
                for relative, expected_hash in lock.get("artifact_hashes", {}).items():
                    path = out_root / relative
                    check(path.is_file() and file_hash(path) == expected_hash,
                          f"fold{fold}: locked artifact missing/modified: {relative}")

            csv_path = out_root / f"split_manifest_fold{fold}.csv"
            check(csv_path.is_file() and csv_matches(csv_path, rows, FIELDS), f"fold{fold}: CSV/JSONL mismatch")
            check(rows == expected_folds[fold], f"fold{fold}: allocation differs from deterministic video-aware plan")
            image_ids = [row["image_path"] for row in rows]
            check(len(image_ids) == len(set(image_ids)) and set(image_ids) == set(universe),
                  f"fold{fold}: duplicate, missing or unexpected image")
            check(all(row["split"] in SPLITS for row in rows), f"fold{fold}: invalid split name")
            scene_counts = {}
            for scene, count in sorted(totals.items()):
                actual = {split: sum(row["scene"] == scene and row["split"] == split for row in rows)
                          for split in SPLITS}
                check(actual == quota(count), f"fold{fold}/{scene}: quota mismatch")
                scene_counts[scene] = actual
            for split in SPLITS:
                listed = (directory / f"{split}.txt").read_text(encoding="utf-8").splitlines()
                expected = {row["image_path"] for row in rows if row["split"] == split}
                normalized = {Path(path).resolve().as_posix() for path in listed}
                check(len(listed) == len(set(listed)) and normalized == expected,
                      f"fold{fold}/{split}: list membership mismatch or duplicate")
                for path in listed:
                    image = Path(path)
                    check(image.is_file(), f"Missing image: {path}")
                    parts = list(image.parts)
                    if "images" in parts:
                        parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
                    label = Path(*parts).with_suffix(".txt")
                    source_row = universe.get(image.resolve().as_posix())
                    if args_materialize_is_symlink(lock_path):
                        source_row = next((r for r in rows if r["split"] == split and
                                           Path(r["image_path"]).name == image.name), source_row)
                    check(label.is_file(), f"Missing label for {path}: {label}")
                    if source_row and not args_materialize_is_symlink(lock_path):
                        check(label.resolve().as_posix() == source_row["label_path"], f"Image/label pair mismatch: {path}")

            config = yaml.safe_load((directory / f"data_fold{fold}.yaml").read_text(encoding="utf-8"))
            for split in SPLITS:
                check(Path(config[split]).resolve() == (directory / f"{split}.txt").resolve(),
                      f"fold{fold}: YAML {split} path mismatch")
            check(config.get("names") == report["names"], f"fold{fold}: YAML class names mismatch")
            check(Path(config.get("path", "")).resolve() == out_root, f"fold{fold}: YAML root mismatch")

            allocation = video_allocations(rows, fold)
            fields = ["fold", "scene", "video_id", "n_frames", "n_test", "n_val", "n_train",
                      "coverage_sets", "feasible", "reason"]
            for kind in ("video_coverage", "video_allocation"):
                path = directory / f"{kind}_fold{fold}.csv"
                check(path.is_file() and csv_matches(path, allocation, fields), f"fold{fold}: {kind} mismatch")
            real = [item for item in allocation if not item["video_id"].startswith("__unparsed__:")]
            coverage = {str(n): sum(item["coverage_sets"] == n for item in real) for n in (1, 2, 3)}
            dispersion = {}
            for scene in totals:
                local = [item for item in real if item["scene"] == scene]
                denom = len(local)
                at_least_two = sum(item["coverage_sets"] >= 2 for item in local)
                all_three = sum(item["coverage_sets"] == 3 for item in local)
                dispersion[scene] = {
                    "videos": denom,
                    "at_least_two_sets": at_least_two,
                    "at_least_two_ratio": at_least_two / denom if denom else None,
                    "all_three_sets": all_three,
                    "all_three_ratio": all_three / denom if denom else None,
                }
            counts = {split: sum(row["split"] == split for row in rows) for split in SPLITS}
            test_hash = file_hash(directory / "test.txt")
            check((directory / f"test_hash_fold{fold}.txt").read_text(encoding="utf-8").strip() == test_hash,
                  f"fold{fold}: test hash file mismatch")
            stats[fold] = {
                "scenes": scene_counts,
                "counts": counts,
                "ratios": {split: counts[split] / len(rows) for split in SPLITS},
                "test_hash": test_hash,
                "video_coverage_counts": coverage,
                "dispersion": dispersion,
                "videos_not_in_all_three_sets": [item for item in real if item["coverage_sets"] < 3],
            }
            summary_path = directory / f"split_summary_fold{fold}.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            check(summary.get("counts") == counts and summary.get("test_hash", test_hash) == test_hash,
                  f"fold{fold}: summary mismatch")
            stats[fold]["test_rows"] = {row["image_path"] for row in rows if row["split"] == "test"}
            stats[fold]["split_rows"] = {split: {row["image_path"] for row in rows if row["split"] == split}
                                          for split in SPLITS}
            result["training_commands"].append(
                f'yolo detect train model=yolo11n.pt data="{(directory / f"data_fold{fold}.yaml").as_posix()}" '
                f'epochs=100 imgsz=640 seed={base_seed + fold * seed_stride} deterministic=True '
                f'project=runs/linshe name=fold{fold}'
            )

        result["missing_folds"] = sorted(set(range(3)) - set(folds))
        if result["missing_folds"]:
            warnings.append(f"Folds not generated yet: {result['missing_folds']}")
        for left, right in combinations(sorted(folds), 2):
            pair = {}
            for split in SPLITS:
                pair[split] = jaccard(stats[left]["split_rows"][split], stats[right]["split_rows"][split])
            result["pairwise"][f"{left}-{right}"] = pair
        test_hashes = [stats[fold]["test_hash"] for fold in sorted(stats)]
        result["test_hashes"] = {str(fold): stats[fold]["test_hash"] for fold in sorted(stats)}
        if len(folds) == 3 and len({tuple(sorted(stats[fold]["test_rows"])) for fold in folds}) == 1:
            warnings.append("All three independent test sets are identical; inspect seeds or strategy")
        for fold in list(stats):
            stats[fold].pop("test_rows", None)
            stats[fold].pop("split_rows", None)
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError, yaml.YAMLError, json.JSONDecodeError) as exc:
        errors.append(f"Validation could not complete: {type(exc).__name__}: {exc}")

    result["status"] = "failed" if errors else "passed"
    atomic_json(out_root / "validate_report.json", result)
    lines = ["# Split validation", "", f"Status: {result['status']}", "",
             f"Strategy: {STRATEGY}/{VERSION}", "",
             "Independent stratified holdouts; each fold has its own test set.", "",
             "| Fold | Scene | Train | Val | Test |", "|---:|---|---:|---:|---:|"]
    for fold, fold_stats in stats.items():
        for scene, counts in fold_stats["scenes"].items():
            lines.append(f"| {fold} | {scene} | {counts['train']} | {counts['val']} | {counts['test']} |")
        lines += ["", f"Fold {fold} totals: {fold_stats['counts']}; ratios: {fold_stats['ratios']}",
                  f"Fold {fold} test SHA256: {fold_stats['test_hash']}",
                  f"Video coverage counts (1/2/3 sets): {fold_stats['video_coverage_counts']}",
                  f"Video dispersion by scene: {fold_stats['dispersion']}", ""]
    lines += ["## Pairwise split overlap", "", json.dumps(result["pairwise"], ensure_ascii=False, indent=2),
              "", "Per-video split counts and reasons are in each fold's video_allocation_foldN.csv.", "",
              "## Training commands", "", "```bash", *result["training_commands"], "```", "",
              "## Warnings", "", *warnings, "", "## Errors", "", *errors, ""]
    atomic_text(out_root / "validate_report.md", "\n".join(lines))
    return result


def args_materialize_is_symlink(lock_path):
    try:
        return json.loads(lock_path.read_text(encoding="utf-8")).get("materialize") == "symlink"
    except (OSError, json.JSONDecodeError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--scene-map")
    parser.add_argument("--unparsed-policy", choices=("exclude", "random"))
    parser.add_argument("--base-seed", type=int)
    parser.add_argument("--seed-stride", type=int)
    args = parser.parse_args()
    result = validate(args.out_root, args.raw_root, args.scene_map, args.unparsed_policy, args.base_seed, args.seed_stride)
    print(json.dumps({"status": result["status"], "errors": result["errors"], "warnings": result["warnings"]}))
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
