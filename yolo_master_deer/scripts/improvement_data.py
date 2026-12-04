"""Prepare isolated, content-verified data for the approved deer improvement experiments."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from common import DATASETS, IMAGE_SUFFIXES, ROOT, sha256

OUTPUT = ROOT / "runs2"


def write_json(path, value):
    """Write a UTF-8 JSON artifact beneath the new experiment root."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def stratum(labels):
    """Assign an image to a count/median-width joint stratum, without model predictions."""
    if not labels:
        return "empty"
    widths = sorted(row[3] for row in labels)
    middle = len(widths) // 2
    width = widths[middle] if len(widths) % 2 else (widths[middle - 1] + widths[middle]) / 2
    width_bin = sum(width >= edge for edge in (0.05, 0.10, 0.15))
    return f"{'single' if len(labels) == 1 else 'multiple'}_w{width_bin}"


def allocate(total, proportions):
    """Use deterministic largest remainders to allocate a fixed-size stratified subset."""
    counts = {key: math.floor(total * value) for key, value in proportions.items()}
    order = sorted(proportions, key=lambda key: (-(total * proportions[key] - counts[key]), key))
    for key in order[: total - sum(counts.values())]:
        counts[key] += 1
    return counts


def prepare():
    """Copy images and labels so framework cache/repair writes cannot touch the original dataset."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sources = {scene: yaml.safe_load(path.read_text(encoding="utf-8")) for scene, path in DATASETS.items()}
    # The full isolated copy is about 9.5 GB on this dataset; refuse an unsafe partial copy on a full disk.
    if shutil.disk_usage(OUTPUT).free < 12 * 1024**3 and not (OUTPUT / "manifests/data.json").exists():
        raise RuntimeError("At least 12 GiB free space is required for the isolated data copy")
    records = []
    for scene in ("day", "night"):
        derived = {"names": sources[scene]["names"]}
        for split in ("train", "val", "test"):
            image_dir = Path(sources[scene][split])
            target_dir = OUTPUT / "data" / f"{scene}_data" / "images" / split
            label_dir = target_dir.parent.parent / "labels" / split
            target_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            images = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
            for image in images:
                relative = image.relative_to(image_dir)
                source_label = image_dir.parent.parent / "labels" / split / relative.with_suffix(".txt")
                if not source_label.is_file():
                    raise FileNotFoundError(
                        f"Missing label requires review, not silent empty-label creation: {source_label}"
                    )
                labels = [
                    list(map(float, line.split()))
                    for line in source_label.read_text(encoding="utf-8-sig").splitlines()
                    if line.strip()
                ]
                target = target_dir / relative
                target_label = label_dir / relative.with_suffix(".txt")
                for source, dest in ((image, target), (source_label, target_label)):
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if not dest.exists():
                        shutil.copyfile(source, dest)
                    if sha256(source) != sha256(dest):
                        raise RuntimeError(f"Isolated copy differs from original: {dest}")
                records.append(
                    {
                        "scene": scene,
                        "split": split,
                        "original": str(image),
                        "image": str(target),
                        "label": str(target_label),
                        "image_sha256": sha256(target),
                        "label_sha256": sha256(target_label),
                        "labels": labels,
                        "stratum": stratum(labels),
                        "video": image.stem.split("_frame_")[0],
                    }
                )
            derived[split] = str(target_dir)
        config_path = OUTPUT / "configs" / f"{scene}.yaml"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(yaml.safe_dump(derived, sort_keys=False), encoding="utf-8")
        print(f"Prepared isolated {scene} dataset", flush=True)
    mixed = {
        split: [str(OUTPUT / "data" / f"{scene}_data" / "images" / split) for scene in ("day", "night")]
        for split in ("train", "val", "test")
    }
    mixed["names"] = sources["day"]["names"]
    (OUTPUT / "configs/mixed.yaml").write_text(yaml.safe_dump(mixed, sort_keys=False), encoding="utf-8")
    write_json(OUTPUT / "manifests/data.json", records)
    subsets(records)
    galleries(records)


def subsets(records):
    """Freeze test-like validation and temporal training subsampling independently of predictions."""
    val = [row for row in records if row["scene"] == "day" and row["split"] == "val"]
    test = [row for row in records if row["scene"] == "day" and row["split"] == "test"]
    buckets = defaultdict(list)
    for row in val:
        buckets[row["stratum"]].append(row["image"])
    test_counts = Counter(row["stratum"] for row in test)
    proportions = {key: count / len(test) for key, count in test_counts.items()}
    for size in range(len(val), 0, -1):
        counts = allocate(size, proportions)
        if all(count <= len(buckets[key]) for key, count in counts.items()):
            break
    else:
        raise RuntimeError("No feasible test-like validation subset")
    rng = random.Random(20261107)
    selected = sorted(image for key, count in counts.items() for image in rng.sample(buckets[key], count))
    manifest_dir = OUTPUT / "manifests"
    subset_path = manifest_dir / "val_test_like.txt"
    subset_path.write_text("\n".join(selected) + "\n", encoding="utf-8")
    config = yaml.safe_load((OUTPUT / "configs/day.yaml").read_text(encoding="utf-8"))
    config["val"] = str(subset_path)
    (OUTPUT / "configs/day_test_like.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    write_json(
        manifest_dir / "val_test_like.json",
        {
            "sampling_seed": 20261107,
            "size": size,
            "test_counts": test_counts,
            "val_counts": dict(Counter(row["stratum"] for row in val)),
            "selected_counts": counts,
            "manifest_sha256": sha256(subset_path),
            "warning": "Small matched subset; report its size and residual composition, not a causal gap.",
        },
    )
    train = [row for row in records if row["scene"] == "day" and row["split"] == "train"]
    video_counts = Counter(row["video"] for row in train if "20260630" in row["video"])
    dominant = [video for video, _ in video_counts.most_common(2)]
    kept = []
    positions = Counter()
    for row in train:
        positions[row["video"]] += 1
        if row["video"] not in dominant or positions[row["video"]] % 2 == 1:
            kept.append(row["image"])
    train_list = manifest_dir / "day_train_half_dominant.txt"
    train_list.write_text("\n".join(kept) + "\n", encoding="utf-8")
    config["val"] = str(OUTPUT / "data/day_data/images/val")
    config["train"] = str(train_list)
    (OUTPUT / "configs/day_half_dominant.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    write_json(
        manifest_dir / "training_candidates.json",
        {
            "dominant_videos": dominant,
            "dominant_counts": {video: video_counts[video] for video in dominant},
            "original_train": len(train),
            "subsampled_train": len(kept),
            "empty_train": sum(not row["labels"] for row in train),
            "negative_minimum": math.ceil(len(train) * 0.05 / 0.95),
            "negative_maximum": math.floor((0.12 * len(train) - sum(not row["labels"] for row in train)) / 0.88),
        },
    )


def galleries(records):
    """Render numbered contact sheets for explicit visual review of empty-label candidates."""
    from PIL import Image, ImageDraw

    candidates = [row for row in records if row["scene"] == "day" and not row["labels"]]
    write_json(OUTPUT / "manifests/negative_candidates.json", candidates)
    for split in ("train", "val", "test"):
        rows = [(index, row) for index, row in enumerate(candidates) if row["split"] == split]
        for offset in range(0, len(rows), 12):
            page = rows[offset : offset + 12]
            sheet = Image.new("RGB", (1600, 4 * 330), "white")
            draw = ImageDraw.Draw(sheet)
            for cell, (index, row) in enumerate(page):
                with Image.open(row["image"]) as source:
                    thumb = source.convert("RGB")
                    thumb.thumbnail((530, 298))
                    x, y = (cell % 3) * 533, (cell // 3) * 330
                    sheet.paste(thumb, (x, y))
                    draw.text((x + 4, y + 300), f"#{index} {split}: {Path(row['image']).name[:52]}", fill="black")
            dest = OUTPUT / "diagnostics" / f"negative_{split}_{offset // 12:02}.jpg"
            dest.parent.mkdir(parents=True, exist_ok=True)
            sheet.save(dest, quality=90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Copy and verify data; default only prints planned work")
    args = parser.parse_args()
    if args.run:
        prepare()
    else:
        print(f"Dry-run: copy and hash originals into {OUTPUT / 'data'}, freeze subsets and render review sheets")
