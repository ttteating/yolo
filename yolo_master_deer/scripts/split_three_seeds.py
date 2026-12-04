#!/usr/bin/env python3
"""Split the four raw LabelMe scenes independently for three random seeds."""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SCENES = ('day/indoor', 'day/outdoor', 'night/indoor', 'night/outdoor')
SEEDS = (42, 88, 123)
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}


def scene_folders(root, scene_map=None):
    if scene_map:
        result = []
        for item in scene_map.split(','):
            name, sep, relative = item.strip().partition('=')
            relative = relative if sep else name
            folder = (root / relative).resolve()
            if root.resolve() not in folder.parents:
                raise ValueError('Scene path must stay inside the data root: {}'.format(relative))
            result.append((name, folder))
    else:
        defaults = [(scene, root / scene) for scene in SCENES]
        if all(folder.is_dir() for _, folder in defaults):
            result = defaults
        else:
            result = []
            for folder in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name.casefold()):
                has_images = any(p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in folder.rglob('*'))
                if has_images:
                    result.append((folder.name, folder))
    if len(result) != 4 or len({name for name, _ in result}) != 4:
        raise ValueError('Expected exactly four scenes; use --scene-map name=relative/path,...')
    for name, folder in result:
        if not name or not folder.is_dir():
            raise ValueError('Missing or invalid scene directory: {}'.format(folder))
    return result


def sample_key(path, scene_root):
    """Match image/label pairs by scene-relative path, ignoring images/labels folders."""
    parts = list(path.relative_to(scene_root).parts)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index].casefold() in ('images', 'labels', 'json', 'annotations', 'annotation', 'ann'):
            del parts[index]
            break
    return Path(*parts).with_suffix('').as_posix().casefold()


def discover(root, scene_map=None):
    records, orphan_labels, scenes = [], [], []
    for scene, folder in scene_folders(root, scene_map):
        scenes.append(scene)
        files = sorted((p for p in folder.rglob('*') if p.is_file()), key=lambda p: p.as_posix())
        images = [p for p in files if p.suffix.lower() in IMAGE_EXTENSIONS]
        if not images:
            raise ValueError('No images in scene: {}'.format(scene))
        image_map = {}
        for image in images:
            key = sample_key(image, folder)
            if key in image_map:
                raise ValueError('Duplicate image path key in scene {}: {}'.format(scene, key))
            image_map[key] = image
        labels_by_ext = {
            '.json': defaultdict(list),
            '.txt': defaultdict(list),
        }
        for path in files:
            if path.suffix.lower() in labels_by_ext:
                labels_by_ext[path.suffix.lower()][sample_key(path, folder)].append(path)
        for ext, mapping in labels_by_ext.items():
            duplicates = [key for key, paths in mapping.items() if len(paths) > 1]
            if duplicates:
                raise ValueError('Duplicate {} labels in scene {}: {}'.format(ext, scene, duplicates[:5]))
        for key, image in image_map.items():
            json_labels = labels_by_ext['.json'].get(key, [])
            txt_labels = labels_by_ext['.txt'].get(key, [])
            records.append({
                'scene': scene,
                'scene_root': folder,
                'image': image,
                'json_label': json_labels[0] if json_labels else None,
                'txt_label': txt_labels[0] if txt_labels else None,
            })
        for ext, mapping in labels_by_ext.items():
            orphan_labels.extend((ext, paths[0]) for key, paths in mapping.items() if key not in image_map)

    # Retain the legacy cross-scene LabelMe pairing when imagePath uniquely identifies a missing image.
    missing_by_stem = defaultdict(list)
    orphan_json_by_stem = defaultdict(list)
    for record in records:
        if record['json_label'] is None:
            missing_by_stem[record['image'].stem.casefold()].append(record)
    for ext, label in orphan_labels:
        if ext == '.json':
            orphan_json_by_stem[label.stem.casefold()].append(label)
    matched = set()
    for stem, candidates in orphan_json_by_stem.items():
        targets = missing_by_stem.get(stem, [])
        if not targets:
            continue
        if len(targets) != 1 or len(candidates) != 1:
            raise ValueError('Ambiguous cross-scene JSON annotation: {}'.format(stem))
        label = candidates[0]
        data = json.loads(label.read_text(encoding='utf-8-sig'))
        image_path = Path(data.get('imagePath', '').replace('\\', '/')).name.casefold()
        if image_path != targets[0]['image'].name.casefold():
            raise ValueError('Cross-scene annotation imagePath mismatch: {}'.format(label))
        targets[0]['json_label'] = label
        matched.add(label)
    return records, [(ext, label) for ext, label in orphan_labels if label not in matched], scenes


def link_file(source, target):
    """Create an idempotent symlink to a source asset without copying it."""
    source = source.resolve(strict=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        if target.resolve(strict=True) != source:
            raise ValueError('Existing symlink has a different target: {}'.format(target))
    elif target.exists():
        raise ValueError('Refusing to overwrite existing output: {}'.format(target))
    else:
        target.symlink_to(source)


def asset_relative_path(path, scene_root):
    """Retain nested structure below the images/labels/json directory, if present."""
    parts = list(path.relative_to(scene_root).parts)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index].casefold() in ('images', 'labels', 'json', 'annotations', 'annotation', 'ann'):
            del parts[index]
            break
    return Path(*parts)


def scene_root_for(path, roots):
    for scene_root in roots.values():
        try:
            path.relative_to(scene_root)
            return scene_root
        except ValueError:
            continue
    raise ValueError('Asset is outside all configured scene directories: {}'.format(path))


def run(root, out, dry_run=False, materialize='symlink', scene_map=None):
    root, out = root.resolve(), out.resolve()
    if not root.is_dir():
        raise ValueError('Input directory does not exist: {}'.format(root))
    if out == root or root in out.parents or out in root.parents:
        raise ValueError('Input and output must be separate directories')
    if out.exists() and not dry_run:
        raise ValueError('Output already exists; choose a new path: {}'.format(out))
    records, orphans, scenes = discover(root, scene_map)
    scene_roots = {record['scene']: record['scene_root'] for record in records}
    missing_json = [r for r in records if r['json_label'] is None]
    missing_txt = [r for r in records if r['txt_label'] is None]
    print('Images: {}; without JSON: {}; without YOLO TXT: {}; orphan annotations: {}'.format(
        len(records), len(missing_json), len(missing_txt), len(orphans)))
    if not dry_run:
        out.mkdir(parents=True)
        with (out / 'unmatched.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(('kind', 'path'))
            writer.writerows(('image_without_json', r['image'].relative_to(root).as_posix()) for r in missing_json)
            writer.writerows(('image_without_txt', r['image'].relative_to(root).as_posix()) for r in missing_txt)
            writer.writerows(('orphan_{}'.format(ext[1:]), p.relative_to(root).as_posix()) for ext, p in orphans)
    for seed in SEEDS:
        rng = random.Random(seed)
        rows = []
        summary = {}
        for scene in scenes:
            items = [r for r in records if r['scene'] == scene]
            rng.shuffle(items)
            n = len(items)
            # Test and validation are rounded independently; train gets the remainder.
            n_val, n_test = round(n * 0.1), round(n * 0.2)
            n_train = n - n_val - n_test
            groups = (('train', items[:n_train]),
                      ('val', items[n_train:n_train + n_val]),
                      ('test', items[n_train + n_val:]))
            summary[scene] = {name: len(group) for name, group in groups}
            summary[scene]['with_json'] = sum(record['json_label'] is not None for record in items)
            summary[scene]['with_yolo_txt'] = sum(record['txt_label'] is not None for record in items)
            for subset, group in groups:
                for record in group:
                    image = record['image']
                    json_label, txt_label = record['json_label'], record['txt_label']
                    rows.append((subset, scene, image.relative_to(root).as_posix(),
                                 json_label.relative_to(root).as_posix() if json_label else '',
                                 txt_label.relative_to(root).as_posix() if txt_label else ''))
                    if not dry_run and materialize == 'symlink':
                        target = out / ('seed_{}'.format(seed)) / subset / scene
                        scene_root = record['scene_root']
                        link_file(image, target / 'images' / asset_relative_path(image, scene_root))
                        if json_label:
                            label_root = scene_root_for(json_label, scene_roots)
                            link_file(json_label, target / 'json' / asset_relative_path(json_label, label_root))
                        if txt_label:
                            label_root = scene_root_for(txt_label, scene_roots)
                            link_file(txt_label, target / 'labels' / asset_relative_path(txt_label, label_root))
        print('seed {}: {}'.format(seed, summary))
        if not dry_run:
            seed_dir = out / ('seed_{}'.format(seed))
            seed_dir.mkdir(parents=True, exist_ok=True)
            with (seed_dir / 'manifest.csv').open('w', encoding='utf-8-sig', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(('split', 'scene', 'source_image', 'source_json', 'source_txt',
                                 'materialized_image', 'materialized_json', 'materialized_txt'))
                for split, scene, source_image, source_json, source_txt in rows:
                    source_image_path = root / source_image
                    source_json_path = root / source_json if source_json else None
                    source_txt_path = root / source_txt if source_txt else None
                    if materialize == 'symlink':
                        target_dir = seed_dir / split / scene
                        scene_root = scene_roots[scene]
                        materialized_image = (
                            target_dir / 'images' / asset_relative_path(source_image_path, scene_root)
                        ).as_posix()
                        materialized_json = (
                            (target_dir / 'json' / asset_relative_path(
                                source_json_path, scene_root_for(source_json_path, scene_roots)
                            )).as_posix()
                            if source_json_path else ''
                        )
                        materialized_txt = (
                            (target_dir / 'labels' / asset_relative_path(
                                source_txt_path, scene_root_for(source_txt_path, scene_roots)
                            )).as_posix()
                            if source_txt_path else ''
                        )
                    else:
                        materialized_image = ''
                        materialized_json = ''
                        materialized_txt = ''
                    writer.writerow((split, scene, source_image, source_json, source_txt,
                                     materialized_image, materialized_json, materialized_txt))
            (seed_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path, help='Raw data directory containing four scenes')
    parser.add_argument('--output', required=True, type=Path, help='New output directory (must not exist)')
    parser.add_argument('--dry-run', action='store_true', help='Report counts without writing output files')
    parser.add_argument(
        '--materialize', choices=('symlink', 'none'), default='symlink',
        help='Create output directory symlinks to original assets, or write manifests only (never copies files)',
    )
    parser.add_argument('--scene-map', help='Four comma-separated scene mappings, e.g. day_indoor=白天室内,...')
    args = parser.parse_args()
    try:
        run(args.data, args.output, args.dry_run, args.materialize, args.scene_map)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.exit(1, 'Error: {}\n'.format(exc))


if __name__ == '__main__':
    main()
