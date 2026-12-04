#!/usr/bin/env python3
"""Audit four YOLO scenes without modifying source files."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

try:
    from .common import (
        RATIOS,
        SPLITS,
        STRATEGY,
        VERSION,
        atomic_json,
        atomic_text,
        digest,
        file_hash,
        find_images_and_labels,
        infer_names,
        inspect_label,
        pair_key,
        plan_independent,
        quota,
        safe_output,
        scene_specs,
        video_allocations,
        video_info,
    )
except ImportError:
    from common import (
        RATIOS,
        SPLITS,
        STRATEGY,
        VERSION,
        atomic_json,
        atomic_text,
        digest,
        file_hash,
        find_images_and_labels,
        infer_names,
        inspect_label,
        pair_key,
        plan_independent,
        quota,
        safe_output,
        scene_specs,
        video_allocations,
        video_info,
    )


def audit(raw_root, out_root, scene_map=None, unparsed_policy="exclude", base_seed=20260717, seed_stride=1):
    raw_root, out_root = safe_output(raw_root, out_root)
    scenes, samples, errors, fingerprints = [], [], [], []
    all_names = defaultdict(list)
    for scene, directory in scene_specs(raw_root, scene_map):
        images, labels, ir, lr = find_images_and_labels(directory)
        imap, lmap = defaultdict(list), defaultdict(list)
        for p in images:
            imap[pair_key(p, ir)].append(p)
            all_names[p.name.casefold()].append(str(p))
        for p in labels:
            lmap[pair_key(p, lr)].append(p)
        missing = [str(p) for k, paths in imap.items() if k not in lmap for p in paths]
        orphan = [str(p) for k, paths in lmap.items() if k not in imap for p in paths]
        ambiguous = {
            k: [str(p) for p in imap[k] + lmap[k]]
            for k in imap.keys() | lmap.keys()
            if len(imap[k]) > 1 or len(lmap[k]) > 1
        }
        damaged, invalid, bounds, empty, unparsed = [], [], [], [], []
        classes, videos = Counter(), Counter()
        label_info = {}
        for p in labels:
            info = inspect_label(p)
            label_info[p] = info
            classes.update(info["classes"])
            if info["empty"]:
                empty.append(str(p))
            if not info["format_ok"]:
                invalid.append({"path": str(p), "errors": info["errors"]})
            if info["out_of_bounds"]:
                bounds.append({"path": str(p), "count": info["out_of_bounds"]})
        included = 0
        for image in images:
            label = lmap.get(pair_key(image, ir), [])
            bad_image = False
            try:
                with Image.open(image) as im:
                    im.verify()
                with Image.open(image) as im:
                    im.load()
            except (OSError, ValueError, SyntaxError) as exc:
                damaged.append({"path": str(image), "error": str(exc)})
                bad_image = True
            vid, frame = video_info(image)
            if vid is None:
                unparsed.append(str(image))
                if unparsed_policy == "exclude":
                    continue
                vid, frame = "__unparsed__:" + digest(str(image.relative_to(raw_root)).encode())[:24], ""
            else:
                videos[vid] += 1
            if len(label) != 1 or pair_key(image, ir) in ambiguous or bad_image:
                continue
            info = label_info[label[0]]
            if not info["format_ok"] or info["out_of_bounds"]:
                continue
            row = {
                "image_path": image.resolve().as_posix(),
                "label_path": label[0].resolve().as_posix(),
                "scene": scene,
                "video_id": vid,
                "frame_idx": frame,
            }
            samples.append(row)
            included += 1
            fingerprints.append(
                [
                    scene,
                    image.relative_to(raw_root).as_posix(),
                    file_hash(image),
                    label[0].relative_to(raw_root).as_posix(),
                    file_hash(label[0]),
                ]
            )
        q = quota(included)
        s = {
            "scene": scene,
            "actual_directory": str(directory),
            "images": len(images),
            "labels": len(labels),
            "eligible_images": included,
            "one_to_one": not missing and not orphan and not ambiguous,
            "missing_labels": missing,
            "orphan_labels": orphan,
            "ambiguous_pair_keys": ambiguous,
            "damaged_images": damaged,
            "invalid_labels": invalid,
            "out_of_bounds_boxes": bounds,
            "empty_labels": empty,
            "class_id_box_counts": dict(classes),
            "image_extensions": dict(Counter(p.suffix.lower() for p in images)),
            "label_format": "YOLO txt detection" if not invalid else "invalid/mixed",
            "duplicate_image_filenames": [k for k, v in Counter(p.name.casefold() for p in images).items() if v > 1],
            "video_count": len(videos),
            "video_frames": dict(videos),
            "video_frame_count_distribution": dict(Counter(videos.values())),
            "video_size_buckets": {
                "1": sum(n == 1 for n in videos.values()),
                "2": sum(n == 2 for n in videos.values()),
                "3-4": sum(3 <= n <= 4 for n in videos.values()),
                ">=5": sum(n >= 5 for n in videos.values()),
            },
            "unparsed_video_filenames": unparsed,
            "quota_7_1_2": q,
            "quota_ratios": {k: q[k] / included if included else 0 for k in SPLITS},
            "rounding_error_images": {k: q[k] - included * RATIOS[k] for k in SPLITS},
        }
        scenes.append(s)
        if missing or orphan or ambiguous or damaged or invalid or bounds or not included:
            errors.append(f"{scene}: source integrity failed; see scene details")
    samples.sort(key=lambda r: r["image_path"])
    if len({r["image_path"] for r in samples}) != len(samples):
        errors.append("Resolved source image paths overlap across scenes")
    try:
        names, evidence = infer_names(raw_root, samples)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        names, evidence = {}, []
        errors.append(str(exc))
    folds = plan_independent(samples, base_seed, seed_stride)
    allocations = {str(f): video_allocations(rows, f) for f, rows in folds.items()}
    fold_quotas = {
        str(f): {
            scene: {split: sum(row["scene"] == scene and row["split"] == split for row in rows) for split in SPLITS}
            for scene in sorted({row["scene"] for row in samples})
        }
        for f, rows in folds.items()
    }
    report = {
        "raw_root": str(raw_root),
        "strategy": STRATEGY,
        "strategy_version": VERSION,
        "unparsed_policy": unparsed_policy,
        "base_seed": base_seed,
        "seed_stride": seed_stride,
        "names": names,
        "names_evidence": evidence,
        "scenes": scenes,
        "fold_seeds": {str(f): base_seed + f * seed_stride for f in range(3)},
        "fold_quotas": fold_quotas,
        "errors": errors,
        "total_images": sum(s["images"] for s in scenes),
        "eligible_images": len(samples),
        "dataset_hash": digest(json.dumps(sorted(fingerprints), ensure_ascii=False).encode()),
        "duplicate_filenames_global": {k: v for k, v in all_names.items() if len(v) > 1},
        "rounding": "Python round (ties to even); each scene independently uses test=round(n*0.2), val=round(n*0.1), train=n-test-val.",
        "dispersion_preview": {f: [a for a in rows if a["coverage_sets"] < 3] for f, rows in allocations.items()},
        "preview_note": "Exact independent per-fold plan; unknown source images are sampled from a scene-local random pool and excluded from real video coverage.",
    }
    atomic_json(out_root / "audit_report.json", report)
    lines = [
        "# Dataset audit",
        "",
        f"Strategy: {STRATEGY}/{VERSION}; unparsed policy: {unparsed_policy}",
        "",
        "| Scene | Images | Labels | Eligible | Train | Val | Test |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in scenes:
        q = s["quota_7_1_2"]
        lines.append(
            f"| {s['scene']} | {s['images']} | {s['labels']} | {s['eligible_images']} | {q['train']} | {q['val']} | {q['test']} |"
        )
    lines += ["", report["rounding"], "", f"Names: {names}; evidence: {evidence}", ""]
    for s in scenes:
        lines += [
            f"## {s['scene']}",
            "",
            f"Directory: {s['actual_directory']}",
            f"Extensions: {s['image_extensions']}; class box counts: {s['class_id_box_counts']}",
            f"Missing/orphan/ambiguous/damaged/invalid/out-of-bounds: {len(s['missing_labels'])}/{len(s['orphan_labels'])}/{len(s['ambiguous_pair_keys'])}/{len(s['damaged_images'])}/{len(s['invalid_labels'])}/{sum(x['count'] for x in s['out_of_bounds_boxes'])}",
            f"Empty labels: {len(s['empty_labels'])}; videos: {s['video_count']}; unparsed: {len(s['unparsed_video_filenames'])}",
            f"Video size buckets: {s['video_size_buckets']}; frame histogram: {s['video_frame_count_distribution']}",
            f"Ratios: {s['quota_ratios']}; rounding error in images: {s['rounding_error_images']}",
            "",
        ]
    lines += [
        "## Dispersion preview",
        "",
        report["preview_note"],
        "",
        "Singletons cannot span sets; two-frame videos can span at most two sets. Full per-video reasons and excluded filename lists are in audit_report.json.",
        "",
    ]
    for f, rows in allocations.items():
        counts = Counter(a["coverage_sets"] for a in rows if not a["video_id"].startswith("__unparsed__:"))
        lines.append(f"Fold {f}: seed={report['fold_seeds'][f]}; real-video coverage counts: {dict(counts)}")
        for scene, scene_quota in fold_quotas[f].items():
            lines.append(f"  {scene}: {scene_quota}")
    lines += ["", "## Errors", "", *errors]
    atomic_text(out_root / "audit_report.md", "\n".join(lines) + "\n")
    return report, samples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--scene-map")
    p.add_argument("--unparsed-policy", choices=("exclude", "random"), default="exclude")
    p.add_argument("--base-seed", type=int, default=20260717)
    p.add_argument("--seed-stride", type=int, default=1)
    a = p.parse_args()
    try:
        report, _ = audit(a.raw_root, a.out_root, a.scene_map, a.unparsed_policy, a.base_seed, a.seed_stride)
        print(
            json.dumps(
                {"total": report["total_images"], "eligible": report["eligible_images"], "errors": report["errors"]},
                ensure_ascii=True,
            )
        )
        if report["errors"]:
            raise SystemExit(1)
    except (ValueError, OSError) as exc:
        p.exit(1, f"Audit failed: {exc}\n")


if __name__ == "__main__":
    main()
