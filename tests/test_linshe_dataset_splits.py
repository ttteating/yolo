"""Regression checks for independent video-aware stratified split generation."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from PIL import Image

TEST_TMP = Path(__file__).resolve().parents[1] / ".tmp_linshe_tests"
TEST_TMP.mkdir(exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "linshe_dataset"))
from common import allocate_v3, file_hash, plan_independent, quota
from make_splits import run
from validate_splits import validate


class IndependentVideoSplitTests(unittest.TestCase):
    def test_quota_rounding_and_allocation(self):
        self.assertEqual(quota(25), {"train": 18, "val": 2, "test": 5})
        for phase in ("test", "val"):
            for counts in ({"a": 1}, {"a": 1, "b": 2, "c": 7}, {"a": 2, "b": 2, "c": 2},
                           {"a": 5, "b": 5, "c": 100}):
                for target in range(sum(counts.values()) + 1):
                    allocated = allocate_v3(counts, target, phase, seed=123)
                    self.assertEqual(sum(allocated.values()), target)
                    self.assertTrue(all(0 <= allocated[key] <= count for key, count in counts.items()))
                    self.assertEqual(allocated, allocate_v3(counts, target, phase, seed=123))
        allocation = allocate_v3({"a": 5, "b": 5, "c": 100}, 3, "test", seed=123)
        self.assertEqual(sum(allocation.values()), 3)
        self.assertTrue(all(allocation[key] >= 1 for key in ("a", "b", "c")))

    def build(self, root):
        raw = root / "raw"
        for scene in ("a", "b", "c", "d"):
            for kind in ("images", "labels"):
                (raw / scene / kind).mkdir(parents=True)
            for video, count in (("one", 1), ("two", 2), ("five", 5), ("large", 28)):
                for frame in range(count):
                    stem = f"{video}_frame_{frame:06d}"
                    Image.new("RGB", (16, 16)).save(raw / scene / "images" / f"{stem}.jpg")
                    (raw / scene / "labels" / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.2\n")
            Image.new("RGB", (16, 16)).save(raw / scene / "images" / "unknown.png")
            (raw / scene / "labels" / "unknown.txt").write_text("")
        (raw / "data.yaml").write_text("names: [musk deer]\n")
        return raw

    def args(self, raw, out, all_folds=True, fold=0, materialize="none"):
        return Namespace(raw_root=raw, out_root=out, scene_map=None, unparsed_policy="random", base_seed=200,
                         seed_stride=1, split_strategy="video_aware_v3", materialize=materialize,
                         all_folds=all_folds, fold=fold)

    def test_independent_fold_membership_idempotency_and_tamper_detection(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as temp:
            root = Path(temp)
            raw = self.build(root)
            out = root / "splits"
            args = self.args(raw, out)
            run(args)
            hashes = {
                path.relative_to(out).as_posix(): file_hash(path)
                for path in out.rglob("*") if path.is_file() and path.name != ".splits.lock"
            }
            run(args)
            self.assertTrue(all(file_hash(out / path) == value for path, value in hashes.items()))
            test_lists = [(out / f"fold{fold}/test.txt").read_bytes() for fold in range(3)]
            self.assertGreater(len(set(test_lists)), 1)
            for fold in range(3):
                groups = {split: set((out / f"fold{fold}/{split}.txt").read_text().splitlines())
                          for split in ("train", "val", "test")}
                self.assertFalse(groups["train"] & groups["val"])
                self.assertFalse(groups["train"] & groups["test"])
                self.assertFalse(groups["val"] & groups["test"])
            report = json.loads((out / "audit_report.json").read_text())
            self.assertEqual(report["eligible_images"], 148)
            self.assertEqual(sum(len(scene["unparsed_video_filenames"]) for scene in report["scenes"]), 4)
            validation = validate(out)
            self.assertEqual(validation["status"], "passed")
            self.assertEqual(len(validation["pairwise"]), 3)

            tamper = out / "fold0/test.txt"
            original = tamper.read_bytes()
            tamper.write_bytes(original + b"tamper\n")
            self.assertEqual(validate(out)["status"], "failed")
            with self.assertRaisesRegex(ValueError, "locked artifact"):
                run(args)

    def test_single_fold_and_symlink_materialization(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as temp:
            root = Path(temp)
            raw = self.build(root)
            out = root / "single"
            run(self.args(raw, out, all_folds=False, fold=2))
            report = validate(out)
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["missing_folds"], [0, 1])

            try:
                (root / "probe").symlink_to(root / "target")
            except OSError:
                self.skipTest("OS does not permit symbolic links")
            linked = root / "linked"
            run(self.args(raw, linked, materialize="symlink"))
            self.assertEqual(validate(linked)["status"], "passed")
            for fold in range(3):
                for split in ("train", "val", "test"):
                    self.assertTrue((linked / "datasets" / f"fold_{fold}/images/{split}").is_dir())


if __name__ == "__main__":
    unittest.main()
