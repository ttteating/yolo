"""Create a local evaluation-only copy of a locked fixed-test image list."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath

import yaml


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)


def rebase(splits_root: Path, raw_root: Path, out_root: Path) -> dict:
    splits_root, raw_root, out_root = splits_root.resolve(), raw_root.resolve(), out_root.resolve()
    if out_root == raw_root or raw_root in out_root.parents or out_root in raw_root.parents:
        raise ValueError("Evaluation output and source data directories must be disjoint")
    metadata_path = splits_root / "fixed_test/test_strategy.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("strategy") != "video_aware_v2" or metadata.get("strategy_version") != "2.0.1":
        raise ValueError("Expected fixed-test strategy video_aware_v2/2.0.1")
    for relative, expected in metadata["artifact_hashes"].items():
        actual = sha256(splits_root / relative)
        if actual != expected:
            raise ValueError(f"Locked split artifact changed: {relative}")

    source_root = PurePosixPath(metadata["raw_root"])
    source_list = splits_root / "fixed_test/test.txt"
    source_paths = [line.strip() for line in source_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    manifest_path = splits_root / "fixed_test_manifest.jsonl"
    manifest_rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    manifest_images = [row["image_path"] for row in manifest_rows]
    if len(source_paths) != len(set(source_paths)) or set(source_paths) != set(manifest_images):
        raise ValueError("fixed_test/test.txt and fixed_test_manifest.jsonl membership differs")

    mapped, rows = {}, []
    for row in manifest_rows:
        image = PurePosixPath(row["image_path"])
        try:
            relative = image.relative_to(source_root)
        except ValueError as exc:
            raise ValueError(f"Image path is outside metadata raw_root: {image}") from exc
        if len(relative.parts) < 3 or relative.parts[-2] != "images":
            raise ValueError(f"Expected <scene>/images/<filename> path: {relative}")
        target = (raw_root.joinpath(*relative.parts)).resolve()
        if raw_root not in target.parents or not target.is_file():
            raise FileNotFoundError(f"Mapped test image is missing or outside raw root: {target}")
        target_parts = list(target.parts)
        image_component = len(target_parts) - 1 - target_parts[::-1].index("images")
        target_parts[image_component] = "labels"
        label = Path(*target_parts).with_suffix(".txt")
        if not label.is_file():
            raise FileNotFoundError(f"Mapped YOLO label is missing: {label}")
        mapped[row["image_path"]] = target.as_posix()
        rows.append({**row, "source_image_path": row["image_path"], "image_path": target.as_posix(), "label_path": label.as_posix()})

    if len(mapped) != 561:
        raise ValueError(f"Expected 561 fixed test images, found {len(mapped)}")
    original_membership = sorted(PurePosixPath(p).relative_to(source_root).as_posix() for p in source_paths)
    rebased_membership = sorted(
        Path(mapped[p]).relative_to(raw_root).as_posix().replace("\\", "/") for p in source_paths
    )
    if original_membership != rebased_membership:
        raise AssertionError("Path mapping changed fixed-test sample membership")

    fixed_dir = out_root / "fixed_test"
    atomic_text(fixed_dir / "test.txt", "".join(mapped[p] + "\n" for p in source_paths))
    test_hash = sha256(fixed_dir / "test.txt")
    atomic_text(fixed_dir / "test_hash.txt", test_hash + "\n")

    source_fold_yamls = {}
    for fold in range(3):
        fold_name = f"fold{fold}"
        source_yaml = splits_root / fold_name / f"data_{fold_name}.yaml"
        source_data = yaml.safe_load(source_yaml.read_text(encoding="utf-8"))
        if not PurePosixPath(str(source_data["test"]).replace("\\", "/")).as_posix().endswith(
            "/fixed_test/test.txt"
        ):
            raise ValueError(f"{fold_name} does not reference the shared fixed test list")
        if (splits_root / fold_name / "test.txt").read_bytes() != source_list.read_bytes():
            raise ValueError(f"{fold_name}/test.txt differs from the shared fixed test")
        fold_dir = out_root / fold_name
        atomic_text(fold_dir / "test.txt", (fixed_dir / "test.txt").read_text(encoding="utf-8"))
        eval_data = {
            "path": raw_root.as_posix(),
            "train": str((splits_root / fold_name / "train.txt").resolve()).replace("\\", "/"),
            "val": str((splits_root / fold_name / "val.txt").resolve()).replace("\\", "/"),
            "test": str((fixed_dir / "test.txt").resolve()).replace("\\", "/"),
            "names": {int(key): value for key, value in metadata["names"].items()},
        }
        atomic_text(fold_dir / f"data_{fold_name}.yaml", yaml.safe_dump(eval_data, allow_unicode=True, sort_keys=False))
        source_fold_yamls[fold_name] = sha256(source_yaml)

    report = {
        "strategy": metadata["strategy"],
        "strategy_version": metadata["strategy_version"],
        "source_splits_root": splits_root.as_posix(),
        "source_raw_root": metadata["raw_root"],
        "rebased_raw_root": raw_root.as_posix(),
        "source_fixed_test_sha256": metadata["artifact_hashes"]["fixed_test/test.txt"],
        "rebased_fixed_test_paths_sha256": test_hash,
        "fixed_test_count": len(mapped),
        "relative_membership_sha256": hashlib.sha256("\n".join(original_membership).encode()).hexdigest(),
        "source_fold_yaml_sha256": source_fold_yamls,
        "missing_images": 0,
        "missing_labels": 0,
        "manifest_rows": rows,
    }
    atomic_text(out_root / "rebase_report.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    with (out_root / "fixed_test_manifest.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-root", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path)
    args = parser.parse_args()
    out = args.out_root or args.splits_root / "local_eval_windows"
    result = rebase(args.splits_root, args.raw_root, out)
    print(json.dumps({k: v for k, v in result.items() if k != "manifest_rows"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
