"""Offline checks for RT-DETR planning, transfer, loss and paired summaries."""

from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import yaml

from train import ROOT, DATASETS, read_yaml, sha256
from train_rtdetr import build_parser, prepare
from run_rtdetr_batch import build_parser as batch_parser, make_jobs, aggregate


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name) / "baseline"
        self.base.mkdir()
        self.saved = {"epochs": 100, "batch": 16, "imgsz": 640, "seed": 42,
                      "workers": 4, "optimizer": "AdamW", "lr0": 0.001,
                      "amp": True, "deterministic": True, "rect": False,
                      "mosaic": 1.0, "fliplr": 0.5}
        self.report = {"experiment": "paper_baseline", "data": "day", "requested_epochs": 100,
                       "row": {"epoch": 100, "seed": 42}, "training_args": self.saved}
        self.meta = {"dataset_sha256": sha256(DATASETS["day"])}
        self.save()

    def save(self):
        (self.base / "args.yaml").write_text(yaml.safe_dump(self.saved), encoding="utf-8")
        (self.base / "summary.json").write_text(json.dumps(self.report), encoding="utf-8")
        (self.base / "experiment.json").write_text(json.dumps(self.meta), encoding="utf-8")

    def args(self, *extra):
        return build_parser().parse_args(["--baseline-run", str(self.base), *extra])

    def test_paper_controls_are_inherited_and_differences_recorded(self):
        _, _, _, _, settings, differences = prepare(self.args())
        for key in ("epochs", "seed", "imgsz", "batch", "mosaic", "fliplr"):
            self.assertEqual(settings[key], self.saved[key])
        self.assertFalse(settings["amp"])
        self.assertFalse(settings["deterministic"])
        self.assertEqual(settings["lr0"], 0.0001)
        self.assertIn("amp", differences)

    def test_incomplete_baseline_rejected(self):
        self.report["row"]["epoch"] = 20
        self.save()
        with self.assertRaisesRegex(ValueError, "finish"):
            prepare(self.args())

    def test_changed_dataset_rejected(self):
        self.meta["dataset_sha256"] = "changed"
        self.save()
        with self.assertRaisesRegex(ValueError, "differs"):
            prepare(self.args())

    def test_nonfinite_learning_rate_rejected(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            prepare(self.args("--lr0", "nan"))

    def test_duplicate_seed_rejected(self):
        args = batch_parser().parse_args(["--baseline-runs", str(self.base), str(self.base)])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            make_jobs(args)

    def test_distinct_seeds_accept_same_recipe_and_reject_changed_batch(self):
        first = self.base
        self.base = first.parent / "baseline88"
        self.base.mkdir()
        self.saved["seed"] = 88
        self.report["row"]["seed"] = 88
        self.save()
        args = batch_parser().parse_args(["--baseline-runs", str(first), str(self.base)])
        self.assertEqual([j["seed"] for j in make_jobs(args)], [42, 88])
        self.saved["batch"] = 8
        self.save()
        with self.assertRaisesRegex(ValueError, "same scene"):
            make_jobs(args)

    def test_paired_statistics_use_sample_deviation_and_deltas(self):
        batch = Path(self.temp.name)
        for seed, score in ((42, 0.6), (88, 0.8)):
            path = batch / "training" / str(seed)
            path.mkdir(parents=True)
            baseline = {k: 0.5 for k in ("precision", "recall", "map50", "map50-95")}
            result = {k: score for k in baseline}
            result["seed"] = seed
            (path / "comparison.json").write_text(json.dumps({"rows": [baseline, result],
                "metric_delta_rtdetr_minus_yolo": {k: score - 0.5 for k in baseline}}), encoding="utf-8")
        aggregate(batch)
        stats = json.loads((batch / "paired_statistics.json").read_text(encoding="utf-8"))
        row = next(r for r in stats["statistics"] if r["model"] == "rtdetr_minus_yolo")
        self.assertAlmostEqual(row["mean"], 0.2)
        self.assertAlmostEqual(row["sample_std"], 0.1414213562373095)


class ModelTests(unittest.TestCase):
    def test_single_class_transfer_forward_and_training_loss(self):
        os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "Ultralytics"))
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        sys.path.insert(0, str(ROOT / "YOLO-Master"))
        import torch
        from ultralytics.nn.tasks import RTDETRDetectionModel
        from ultralytics.models.rtdetr.train import RTDETRTrainer
        from ultralytics.cfg import get_cfg
        torch.set_num_threads(2)
        # Synthetic 80-class source proves the transfer path without claiming pretrained accuracy.
        cfg = read_yaml(ROOT / "YOLO-Master/ultralytics/cfg/models/rt-detr/rtdetr-l.yaml")
        source = RTDETRDetectionModel(deepcopy(cfg), nc=80, verbose=False)
        builder = object.__new__(RTDETRTrainer)
        builder.data = {"nc": 1, "channels": 3}
        target = builder.get_model(cfg=deepcopy(source.yaml), weights=source, verbose=False)
        self.assertEqual(target.model[-1].nc, 1)
        target_state = target.state_dict()
        compatible = {k: v for k, v in source.state_dict().items()
                      if k in target_state and v.shape == target_state[k].shape}
        self.assertTrue(all(torch.equal(target_state[k], v) for k, v in compatible.items()))
        target.eval()
        with torch.no_grad():
            prediction = target(torch.zeros(1, 3, 128, 128))[0]
        self.assertTrue(torch.isfinite(prediction).all())
        target.args = get_cfg()
        target.nc = 1  # DetectionTrainer.set_model_attributes supplies this before training.
        target.train()
        loss, parts = target({"img": torch.rand(2, 3, 128, 128),
                              "batch_idx": torch.tensor([0, 1]), "cls": torch.zeros(2, 1),
                              "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]] * 2)})
        self.assertTrue(torch.isfinite(loss).all())
        self.assertTrue(torch.isfinite(parts).all())
        loss.sum().backward()
        grads = [p.grad for p in target.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(grad).all() for grad in grads))


if __name__ == "__main__":
    unittest.main()
