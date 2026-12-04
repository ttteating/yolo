"""Shared paths and HBB dataset checks for the deer fine-tuning scripts."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
WEIGHTS = ROOT / "weights" / "YOLO-Master-EsMoE-N.pt"
YOLOV8_WEIGHTS = ROOT / "weights" / "yolov8n.pt"
SPLITS_ROOT = Path(
    os.environ.get("DEER_SPLITS_ROOT", REPO_ROOT / "deer_experiments/linshe_dataset/video_aware_v2_final")
)
DATASETS = {f"fold{f}": SPLITS_ROOT / f"fold{f}" / f"data_fold{f}.yaml" for f in range(3)}
MODEL_LABELS = {
    "master": "YOLO-Master-EsMoE-N",
    "yolov8n": "YOLOv8n",
    "yolov8n_moe": "YOLOv8n + ES-MoE (P2/P3/P4/P5)",
    "yolo11n": "YOLO11n",
    "yolo26n": "YOLO26n",
    "fasterrcnn": "Faster R-CNN ResNet50-FPN",
}
MODEL_WEIGHTS = {
    "master": WEIGHTS,
    "yolov8n": YOLOV8_WEIGHTS,
    "yolov8n_moe": YOLOV8_WEIGHTS,
    "yolo11n": ROOT / "weights/yolo11n.pt",
    "yolo26n": ROOT / "weights/yolo26n.pt",
    "fasterrcnn": ROOT / "weights/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth",
}
MODEL_YAMLS = {
    "master": "cfg/models/master/v0/det/yolo-master-n.yaml",
    "yolov8n": "cfg/models/v8/yolov8.yaml",
    "yolo11n": "cfg/models/11/yolo11.yaml",
    "yolo26n": "cfg/models/26/yolo26.yaml",
}
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
OFFICIAL_SHA256 = "29e1b93f09b16c8cf7c402f36dcaafc19d4812155631ed45b769e941e4c88c32"


def load_dataset(name: str, splits_root: Path | None = None) -> tuple[Path, dict]:
    """Load a named dataset YAML and validate its HBB layout and labels."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}; choose one of {tuple(DATASETS)}")
    root = (splits_root or SPLITS_ROOT).expanduser().resolve()
    yaml_path = root / name / f"data_{name}.yaml"
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = data.get("names")
    if not isinstance(names, dict) or set(names) != {0} or not isinstance(names[0], str) or not names[0].strip():
        raise ValueError(f"Expected exactly one named class with id 0 in {yaml_path}")

    metadata = json.loads((root / "fixed_test/test_strategy.json").read_text(encoding="utf-8"))
    if metadata.get("strategy") != "video_aware_v2" or metadata.get("strategy_version") != "2.0.1":
        raise ValueError("Expected latest video_aware_v2/2.0.1 fixed-test splits")
    for relative, expected_hash in metadata["artifact_hashes"].items():
        if sha256(root / relative) != expected_hash:
            raise ValueError(f"Fixed test artifact changed: {relative}")
    fixed = root / "fixed_test/test.txt"
    if Path(data["test"]).resolve() != fixed.resolve():
        raise ValueError("data.yaml test must reference the shared fixed_test/test.txt")
    seen = set()
    expected_rows = [
        json.loads(line) for line in (root / f"split_manifest_{name}.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if len({r["image_path"] for r in expected_rows}) != len(expected_rows):
        raise ValueError("Duplicate images in fold manifest")
    audit = json.loads((root / "audit_report.json").read_text(encoding="utf-8"))
    for scene in audit["scenes"]:
        for split, count in scene["quota_7_1_2"].items():
            if sum(r["scene"] == scene["scene"] and r["split"] == split for r in expected_rows) != count:
                raise ValueError(f"Scene quota mismatch: {scene['scene']}/{split}")
    for split in ("train", "val", "test"):
        listing = Path(data[split])
        if not listing.is_file() or sha256(root / name / "test.txt") != sha256(fixed):
            raise ValueError(f"Missing split list or inconsistent test: {listing}")
        images = [Path(line) for line in listing.read_text(encoding="utf-8").splitlines() if line.strip()]
        resolved = [p.resolve().as_posix() for p in images]
        expected = {r["image_path"] for r in expected_rows if r["split"] == split}
        if len(resolved) != len(set(resolved)) or set(resolved) != expected or seen.intersection(resolved):
            raise ValueError(f"Duplicate, overlapping or altered split membership: {name}/{split}")
        seen.update(resolved)
        for image in images:
            if not image.is_file():
                raise FileNotFoundError(image)
            label_file = image_label_path(image)
            if not label_file.is_file():
                raise FileNotFoundError(label_file)
            if label_file.is_file():
                for line_number, line in enumerate(label_file.read_text(encoding="utf-8-sig").splitlines(), 1):
                    fields = line.split()
                    if len(fields) != 5:
                        raise ValueError(f"Expected HBB class/cx/cy/w/h at {label_file}:{line_number}")
                    try:
                        class_id, cx, cy, width, height = map(float, fields)
                    except ValueError as exc:
                        raise ValueError(f"Non-numeric HBB label at {label_file}:{line_number}") from exc
                    valid_center = all(0.0 <= value <= 1.0 for value in (cx, cy))
                    valid_size = 0.0 < width <= 1.0 and 0.0 < height <= 1.0
                    if (
                        not all(math.isfinite(v) for v in (class_id, cx, cy, width, height))
                        or class_id != 0
                        or not valid_center
                        or not valid_size
                    ):
                        raise ValueError(f"Invalid single-class normalized HBB label at {label_file}:{line_number}")
    return yaml_path, data


def image_label_path(image: Path) -> Path:
    """Apply the same last-images-component rule as Ultralytics."""
    parts = list(image.parts)
    if "images" in parts:
        parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
    return Path(*parts).with_suffix(".txt")


def dataset_provenance(yaml_path: Path) -> dict:
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    split_paths = {}
    for split in ("train", "val", "test"):
        path = Path(data[split])
        if not path.is_file():
            # Training YAMLs can retain Linux paths when evaluated on a local Windows copy.
            candidates = [yaml_path.parent / f"{split}.txt"]
            if split == "test":
                candidates.append(yaml_path.parent.parent / "fixed_test" / "test.txt")
            path = next((candidate for candidate in candidates if candidate.is_file()), path)
        split_paths[split] = sha256(path)
    return {
        "dataset_sha256": sha256(yaml_path),
        "split_hashes": split_paths,
        "fold": yaml_path.parent.name,
    }


def validate_run_for_fold(weights: Path, model: str, fold: str, yaml_path: Path) -> dict:
    """Require an evaluation checkpoint to match its training fold and split lists."""
    manifest_path = weights.resolve().parent.parent / "run_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Checkpoint has no run manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    current = dataset_provenance(yaml_path)
    if manifest.get("model_choice") != model:
        raise ValueError(f"Checkpoint model mismatch: manifest={manifest.get('model_choice')}, requested={model}")
    if manifest.get("fold") != fold:
        raise ValueError(f"Checkpoint fold mismatch: manifest={manifest.get('fold')}, requested={fold}")
    if manifest.get("split_hashes") != current["split_hashes"]:
        raise ValueError("Checkpoint was trained with different train/val/fixed-test lists")
    return manifest


def package_root() -> Path:
    return next(
        path for path in REPO_ROOT.iterdir() if path.name.lower() == "ultralytics" and (path / "__init__.py").is_file()
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_local_ultralytics() -> None:
    """Import this checkout even if another editable Ultralytics install exists."""
    if "ultralytics" in sys.modules:
        imported = Path(sys.modules["ultralytics"].__file__).resolve()
        if REPO_ROOT in imported.parents:
            return
        raise RuntimeError(f"A different ultralytics package was imported first: {imported}")

    package_dir = next((path for path in REPO_ROOT.iterdir() if path.name.lower() == "ultralytics"), None)
    if package_dir is None or not (package_dir / "__init__.py").is_file():
        raise FileNotFoundError(f"Could not find the repository's Ultralytics package under {REPO_ROOT}")
    spec = importlib.util.spec_from_file_location(
        "ultralytics",
        package_dir / "__init__.py",
        submodule_search_locations=[str(package_dir)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load repository package at {package_dir}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["ultralytics"] = module
    spec.loader.exec_module(module)
