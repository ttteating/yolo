"""Check aggregation cannot inflate seed counts or merge different recipes."""

import json
from pathlib import Path
import tempfile
import unittest

from summarize_all import collect, export, select_runs, group_statistics


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def add(self, name, seed=42, score=0.6, lr=0.001, epoch=100, stamp="20261101_120000", original=None):
        path = self.root / name
        path.mkdir()
        report = {"experiment": "paper_baseline", "data": "day", "requested_epochs": 100,
                  "run_dir": original or f"/server/{stamp}/seed{seed}",
                  "row": {"实验模型": "YOLOv12n", "场景": "日间", "seed": seed,
                          "epoch": epoch, "best_epoch": 8,
                          "precision": score, "recall": score, "map50": score, "map50-95": score},
                  "training_args": {"lr0": lr}, "metric_source": "best validation"}
        meta = {"pretrained_mapping": {"architecture": "yolo12n"}, "weights_sha256": "w",
                "dataset_sha256": "d", "model_sha256": "m"}
        (path / "summary.json").write_text(json.dumps(report), encoding="utf-8")
        (path / "experiment.json").write_text(json.dumps(meta), encoding="utf-8")
        return path

    def test_copy_and_repeat_do_not_inflate_seed_count_or_select_best(self):
        self.add("old", score=0.9)
        self.add("copy", score=0.9)
        self.add("new", score=0.5, stamp="20261101_130000")
        self.add("seed88", seed=88, score=0.7)
        runs, issues, copies = collect(self.root)
        self.assertFalse(issues)
        self.assertEqual(len(copies), 1)
        select_runs(runs)
        stats = group_statistics(runs)
        self.assertEqual(stats[0]["n_seeds"], 2)
        self.assertAlmostEqual(stats[0]["map50-95_mean"], 0.6)
        self.assertAlmostEqual(stats[0]["map50-95_std"], 0.1414213562373095)

    def test_different_settings_and_short_runs(self):
        self.add("one")
        self.add("two", seed=88, lr=0.0001)
        self.add("short", seed=188, epoch=20)
        runs, _, _ = collect(self.root)
        select_runs(runs)
        stats = group_statistics(runs)
        self.assertEqual(len(stats), 2)
        self.assertTrue(all(r["n_seeds"] == 1 and r["map50-95_std"] is None for r in stats))
        self.assertFalse(next(r for r in runs if r["seed"] == 188)["selected"])

    def test_yaml_format_does_not_split_architecture(self):
        first = self.add("one")
        second = self.add("two", seed=88)
        (first / "model_source.yaml").write_bytes(b"nc: 1\r\n")
        (second / "model_source.yaml").write_bytes(b"# comment\nnc: 1\n")
        runs, _, _ = collect(self.root)
        self.assertEqual(runs[0]["group"], runs[1]["group"])

    def test_exclude_policy_and_unfinished_inventory(self):
        self.add("one", score=0.9)
        self.add("two", score=0.5, stamp="20261101_130000")
        missing = self.root / "unfinished"
        missing.mkdir()
        (missing / "results.csv").write_text("epoch\n1\n")
        runs, issues, _ = collect(self.root)
        select_runs(runs, "exclude")
        self.assertFalse(any(r["selected"] for r in runs))
        self.assertEqual(len(issues), 1)

    def test_curve_drop_and_export(self):
        path = self.add("one", epoch=100)
        (path / "results.csv").write_text("epoch,metrics/mAP50-95(B)\n8,0.6\n100,0.5\n")
        runs, stats = export(self.root, self.root / "out")
        self.assertAlmostEqual(runs[0]["best_minus_last"], 0.1)
        self.assertEqual(len(stats), 1)
        self.assertTrue((self.root / "out" / "report.md").is_file())

    def test_early_stop_with_patience_is_included_but_short_run_is_not(self):
        path = self.add("early", epoch=28)
        report = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        report["training_args"]["patience"] = 20
        (path / "summary.json").write_text(json.dumps(report), encoding="utf-8")
        self.add("interrupted", seed=88, epoch=15)
        runs, _, _ = collect(self.root)
        select_runs(runs)
        first = next(r for r in runs if r["seed"] == 42)
        self.assertEqual(first["status"], "early_stop_inferred")
        self.assertTrue(first["selected"])
        self.assertFalse(next(r for r in runs if r["seed"] == 88)["selected"])


if __name__ == "__main__":
    unittest.main()
