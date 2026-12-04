"""Shared read-only dataset inspection and deterministic video-aware allocation."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

STRATEGY = "video_aware_v3"
VERSION = "1.0.0"
VIDEO_RE = re.compile(r"^(.+)_frame_(\d+)\.(jpg|jpeg|png|bmp)$", re.IGNORECASE)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")
RATIOS = dict(zip(SPLITS, (0.7, 0.1, 0.2)))
FIELDS = ["image_path", "label_path", "scene", "video_id", "frame_idx", "fold", "split", "selection_reason"]


def safe_output(raw, out):
    raw, out = raw.resolve(), out.resolve()
    if raw == out or raw in out.parents or out in raw.parents:
        raise ValueError("Output and raw directories must be disjoint (including resolved symlinks)")
    if not raw.is_dir():
        raise FileNotFoundError(raw)
    return raw, out


def atomic_text(path, content):
    if any(p.is_symlink() for p in path.parents):
        raise ValueError(f"Refusing output through a directory symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"Refusing output file symlink: {path}")
    tmp = path.with_name(path.name + ".tmp")
    if tmp.is_symlink():
        raise ValueError(f"Refusing temporary symlink: {tmp}")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(content)
    tmp.replace(path)


def atomic_json(path, obj):
    atomic_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path, rows, fields):
    import io

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, stream.getvalue())


def write_manifests(path, rows):
    write_csv(path.with_suffix(".csv"), rows, FIELDS)
    atomic_text(path.with_suffix(".jsonl"), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def quota(n):
    # Python round: ties to even, matching the requested formula exactly.
    t, v = round(n * 0.2), round(n * 0.1)
    return {"train": n - t - v, "val": v, "test": t}


def scene_specs(raw, mapping):
    specs = []
    if mapping:
        for item in mapping.split(","):
            code, sep, directory = item.strip().partition("=")
            specs.append((code, raw / (directory if sep else code)))
    else:
        specs = [(p.name, p) for p in sorted(raw.iterdir()) if p.is_dir() and p.name not in {"images", "labels"}]
        if not specs and (raw / "images").is_dir():
            specs = [(p.name, raw / p.name) for p in sorted((raw / "images").iterdir()) if p.is_dir()]
    if len(specs) != 4 or len({s for s, _ in specs}) != 4:
        raise ValueError("Exactly four unique scenes required; use --scene-map code=relative/path,...")
    for code, directory in specs:
        if not code or code in {".", ".."} or "/" in code or "\\" in code:
            raise ValueError(f"Unsafe scene code: {code}")
        if raw.resolve() not in directory.resolve().parents:
            raise ValueError(f"Scene outside raw root: {directory}")
    return specs


def find_images_and_labels(directory):
    if (directory / "images").is_dir() and (directory / "labels").is_dir():
        ir, lr = directory / "images", directory / "labels"
    elif (directory.parent / "images" / directory.name).is_dir():
        ir, lr = directory.parent / "images" / directory.name, directory.parent / "labels" / directory.name
    elif directory.is_dir():
        ir = lr = directory
    else:
        raise FileNotFoundError(directory)
    images = sorted(p for p in ir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    labels = sorted(
        p for p in lr.rglob("*") if p.is_file() and p.suffix.lower() == ".txt" and p.name not in {"classes.txt"}
    )
    return images, labels, ir, lr


def pair_key(path, root):
    return path.relative_to(root).with_suffix("").as_posix().casefold()


def video_info(path):
    match = VIDEO_RE.fullmatch(path.name)
    return (match[1], int(match[2])) if match else (None, None)


def inspect_label(path):
    result = {"format_ok": True, "empty": False, "classes": Counter(), "out_of_bounds": 0, "errors": [], "rows": []}
    try:
        content = path.read_text(encoding="utf-8-sig").strip()
        result["empty"] = not content
        for i, line in enumerate(content.splitlines(), 1):
            try:
                values = [float(x) for x in line.split()]
                if len(values) != 5 or not all(math.isfinite(x) for x in values):
                    raise ValueError("Expected five finite YOLO detection fields")
                c, x, y, w, h = values
                if c < 0 or not c.is_integer():
                    raise ValueError("Invalid class id")
                result["classes"][int(c)] += 1
                result["rows"].append(values)
                if min(w, h) <= 0 or min(x - w / 2, y - h / 2) < -1e-6 or max(x + w / 2, y + h / 2) > 1 + 1e-6:
                    result["out_of_bounds"] += 1
            except ValueError as exc:
                result["errors"].append(f"line {i}: {exc}")
    except (OSError, UnicodeError) as exc:
        result["errors"].append(str(exc))
    result["format_ok"] = not result["errors"]
    return result


def infer_names(raw, samples):
    ids = set()
    for row in samples:
        ids.update(inspect_label(Path(row["label_path"]))["classes"])
    candidates, evidence = [], []
    for p in sorted(raw.rglob("*")):
        if p.suffix.lower() in {".yaml", ".yml"}:
            obj = yaml.safe_load(p.read_text(encoding="utf-8-sig"))
            if isinstance(obj, dict) and "names" in obj:
                names = obj["names"]
                names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
                candidates.append(names)
                evidence.append(str(p))
        elif p.name == "classes.txt":
            candidates.append(dict(enumerate(p.read_text(encoding="utf-8-sig").splitlines())))
            evidence.append(str(p))
    if not candidates:
        # Match LabelMe rectangle geometry to YOLO boxes, rather than guessing ID order.
        mapping = defaultdict(set)
        by_stem = defaultdict(list)
        for sample in samples:
            by_stem[Path(sample["image_path"]).stem].append(sample)
        for p in sorted(raw.rglob("*.json")):
            obj = json.loads(p.read_text(encoding="utf-8-sig"))
            if not isinstance(obj, dict) or "shapes" not in obj:
                continue
            for row in by_stem.get(Path(obj.get("imagePath", p.stem)).stem, []):
                if row["scene"] not in p.parts and Path(row["image_path"]).parent.parent != p.parent.parent:
                    continue
                w, h = obj.get("imageWidth", 0), obj.get("imageHeight", 0)
                if not w or not h:
                    continue
                for shape in obj["shapes"]:
                    points = shape.get("points", [])
                    if shape.get("shape_type") != "rectangle" or not points:
                        continue
                    xs, ys = zip(*points)
                    box = (
                        (min(xs) + max(xs)) / (2 * w),
                        (min(ys) + max(ys)) / (2 * h),
                        (max(xs) - min(xs)) / w,
                        (max(ys) - min(ys)) / h,
                    )
                    for c, *coords in inspect_label(Path(row["label_path"]))["rows"]:
                        if max(abs(a - b) for a, b in zip(box, coords)) < 0.002:
                            mapping[int(c)].add(shape["label"])
        if mapping and all(len(v) == 1 for v in mapping.values()):
            candidates.append({k: next(iter(v)) for k, v in mapping.items()})
            evidence.append("LabelMe JSON rectangle geometry matched to YOLO class IDs")
    if not candidates or any(x != candidates[0] for x in candidates):
        raise ValueError(
            "Class names missing or conflicting; provide a verified data.yaml/classes.txt in raw data before use"
        )
    names = candidates[0]
    if (
        not ids.issubset(names)
        or set(names) != set(range(len(names)))
        or any(not isinstance(v, str) or not v for v in names.values())
    ):
        raise ValueError(f"Class names must cover observed IDs with contiguous keys: {ids}, {names}")
    return names, evidence


def group_samples(samples):
    groups = defaultdict(list)
    for row in sorted(samples, key=lambda r: r["image_path"]):
        groups[(row["scene"], row["video_id"])].append(row)
    return groups


def allocate(counts, target, phase, seen=(), seed=0):
    """Hamilton allocation, then quota-preserving transfers for soft video coverage."""
    keys = sorted(counts)
    n = sum(counts.values())
    if target < 0 or target > n:
        raise ValueError("Impossible allocation target")
    if not keys:
        return {}
    rng = random.Random(seed)
    tie = {k: rng.random() for k in keys}
    # Integer arithmetic avoids floating-point remainder ties.
    result = {k: counts[k] * target // n for k in keys}
    rank = sorted(keys, key=lambda k: (-(counts[k] * target % n), tie[k], k))
    for k in rank[: target - sum(result.values())]:
        result[k] += 1

    def unknown(k):
        return isinstance(k, tuple) and k[1] == "__unknown_random_pool__"

    upper = {k: counts[k] - (counts[k] >= 2 and not unknown(k)) for k in keys}
    # Preserve at least one frame outside the selected split whenever feasible.
    for k in keys:
        while result[k] > upper[k]:
            dest = [j for j in keys if result[j] < upper[j]]
            if not dest:
                break
            j = max(dest, key=lambda j: (counts[j] * target / n - result[j], tie[j]))
            result[k] -= 1
            result[j] += 1
    eligible = [k for k in keys if not unknown(k) and counts[k] >= (5 if phase == "test" else 2)]
    # Historical coverage is replayed from fold zero even for --fold 2 alone.
    priority = sorted(eligible, key=lambda k: (k in seen if phase == "val" else False, -counts[k], tie[k], k))
    protected = set()
    for k in priority:
        if result[k] == 0:
            donors = [j for j in keys if result[j] > (1 if j in protected else 0)]
            if not donors:
                continue
            j = max(donors, key=lambda j: (result[j] - counts[j] * target / n, tie[j]))
            result[j] -= 1
            result[k] += 1
        protected.add(k)
    assert sum(result.values()) == target and all(0 <= result[k] <= counts[k] for k in keys)
    return result


def choose(samples, target_by_scene, seed, phase, seen=()):
    groups = group_samples(samples)
    # Unknown sources form a random sampling pool, never a claimed real video.
    # Pooling prevents singleton remainders from sending all unknowns to train.
    pooled = defaultdict(list)
    for k, items in groups.items():
        key = (k[0], "__unknown_random_pool__") if k[1].startswith("__unparsed__:") else k
        pooled[key].extend(items)
    groups = pooled
    selected = set()
    for scene in sorted(target_by_scene):
        local = {k: len(v) for k, v in groups.items() if k[0] == scene}
        scene_seed = seed + int(digest(scene.encode())[:16], 16)
        allocation = allocate(local, target_by_scene[scene], phase, seen, scene_seed)
        for k, count in allocation.items():
            rng = random.Random(scene_seed + int(digest(k[1].encode())[:16], 16))
            selected.update(r["image_path"] for r in rng.sample(groups[k], count))
    return selected


def video_allocations(rows, fold):
    result = []
    for (scene, vid), items in group_samples(rows).items():
        c = Counter(r["split"] for r in items)
        n, remaining = len(items), c["train"] + c["val"]
        reasons = []
        if n == 1:
            reasons.append("single_frame_cannot_span_sets")
        elif n == 2:
            reasons.append("two_frames_at_most_two_sets")
        if not (c["test"] and remaining):
            reasons.append("test_quota_or_largest_remainder_priority" if n >= 2 else "test_singleton")
        if not (c["train"] and c["val"]):
            reasons.append("remaining_less_than_two" if remaining < 2 else "val_quota_priority_or_rounding_conflict")
        result.append(
            {
                "fold": fold,
                "scene": scene,
                "video_id": vid,
                "n_frames": n,
                "n_test": c["test"],
                "n_val": c["val"],
                "n_train": c["train"],
                "coverage_sets": sum(c[s] > 0 for s in SPLITS),
                "feasible": bool(c["train"] and c["val"] and c["test"]),
                "reason": ";".join(reasons) or "all_three_sets_covered",
            }
        )
    return result


def plan(samples, test_seed, base_seed):
    by_scene = Counter(r["scene"] for r in samples)
    test = choose(samples, {s: quota(n)["test"] for s, n in by_scene.items()}, test_seed, "test")
    return test, plan_folds(samples, test, base_seed)


def plan_folds(samples, test, base_seed):
    remaining = [r for r in samples if r["image_path"] not in test]
    totals = Counter(r["scene"] for r in samples)
    seen, folds = set(), {}
    for f in range(3):
        val = choose(remaining, {s: quota(n)["val"] for s, n in totals.items()}, base_seed + f, "val", seen)
        seen.update((r["scene"], r["video_id"]) for r in remaining if r["image_path"] in val)
        folds[f] = [
            {
                **r,
                "fold": f,
                "split": "test" if r["image_path"] in test else "val" if r["image_path"] in val else "train",
                "selection_reason": "unknown_source_seeded_random_pool"
                if r["video_id"].startswith("__unparsed__:")
                else "fixed_video_aware_test"
                if r["image_path"] in test
                else "hamilton_soft_video_coverage_seeded_frame_selection",
            }
            for r in samples
        ]
    return folds


def allocate_v3(counts, target, phase, seed):
    """Allocate exact frame quotas with soft per-video coverage bounds."""
    keys = sorted(counts)
    total = sum(counts.values())
    if target < 0 or target > total:
        raise ValueError("Impossible allocation target")
    if not keys:
        return {}
    rng = random.Random(seed)
    tie = {key: rng.random() for key in keys}
    result = {key: counts[key] * target // total for key in keys}
    order = sorted(keys, key=lambda key: (-(counts[key] * target % total), tie[key], key))
    for key in order[: target - sum(result.values())]:
        result[key] += 1

    def unknown(key):
        return isinstance(key, tuple) and key[1] == "__unknown_random_pool__"

    upper = {key: counts[key] - int(counts[key] >= 2 and not unknown(key)) for key in keys}
    if sum(upper.values()) < target:
        # The exact split quota is a hard constraint; relax video coverage first.
        upper = counts.copy()
    for key in keys:
        while result[key] > upper[key]:
            donors = [other for other in keys if result[other] < upper[other]]
            if not donors:
                raise ValueError("Video coverage upper bounds cannot satisfy requested quota")
            recipient = max(donors, key=lambda other: (counts[other] * target / total - result[other], tie[other]))
            result[key] -= 1
            result[recipient] += 1

    min_size = 3 if phase == "test" else 2
    eligible = [key for key in keys if counts[key] >= min_size and not unknown(key)]
    eligible.sort(key=lambda key: (-counts[key], tie[key], key))
    protected = set(eligible[: min(target, len(eligible))])
    for key in protected:
        if result[key] == 0:
            donors = [other for other in keys if result[other] > (1 if other in protected else 0)]
            if not donors:
                # Keep exact quota; the missed soft constraint is reported per video.
                continue
            donor = max(donors, key=lambda other: (result[other] - counts[other] * target / total, tie[other]))
            result[donor] -= 1
            result[key] += 1
    if sum(result.values()) != target or any(not 0 <= result[key] <= counts[key] for key in keys):
        raise AssertionError("Video-aware allocation violated its exact quota")
    return result


def choose_v3(samples, target_by_scene, seed, phase):
    groups = group_samples(samples)
    pooled = defaultdict(list)
    for key, items in groups.items():
        pool_key = (key[0], "__unknown_random_pool__") if key[1].startswith("__unparsed__:") else key
        pooled[pool_key].extend(items)
    selected = set()
    for scene in sorted(target_by_scene):
        local = {key: len(items) for key, items in pooled.items() if key[0] == scene}
        scene_seed = seed + int(digest(scene.encode())[:16], 16)
        allocation = allocate_v3(local, target_by_scene[scene], phase, scene_seed)
        for key, count in allocation.items():
            video_seed = scene_seed + int(digest(key[1].encode())[:16], 16)
            selected.update(row["image_path"] for row in random.Random(video_seed).sample(pooled[key], count))
    return selected


def plan_independent(samples, base_seed, seed_stride=1):
    """Build three independent complete 7:1:2 frame-level holdouts."""
    totals = Counter(row["scene"] for row in samples)
    folds = {}
    for fold in range(3):
        fold_seed = base_seed + fold * seed_stride
        test_seed = fold_seed + int(digest(b"test")[:16], 16)
        val_seed = fold_seed + int(digest(b"val")[:16], 16)
        test = choose_v3(samples, {scene: quota(n)["test"] for scene, n in totals.items()}, test_seed, "test")
        remaining = [row for row in samples if row["image_path"] not in test]
        val = choose_v3(remaining, {scene: quota(n)["val"] for scene, n in totals.items()}, val_seed, "val")
        if test & val:
            raise AssertionError("Fold-local train/val/test selection overlapped")
        folds[fold] = [
            {
                **row,
                "fold": fold,
                "split": "test" if row["image_path"] in test else "val" if row["image_path"] in val else "train",
                "selection_reason": "unparsed_seeded_random_pool"
                if row["video_id"].startswith("__unparsed__:")
                else "video_aware_v3_test_frame_sample"
                if row["image_path"] in test
                else "video_aware_v3_val_frame_sample"
                if row["image_path"] in val
                else "remaining_train_frame",
            }
            for row in samples
        ]
    return folds
