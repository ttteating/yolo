"""Regression tests for the fold/seed matrix, frozen YOLO settings and two-stage adapter."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "yolo_master_deer/scripts"


def module(name):
    spec = importlib.util.spec_from_file_location("deer_cv_" + name, SCRIPTS / (name + ".py"))
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


COMMON = module("common")
os.environ.setdefault("YOLO_CONFIG_DIR", str(COMMON.ROOT / "runtime_config"))
with patch.dict(sys.modules, {"common": COMMON}):
    TRAIN = module("train")
    MATRIX = module("run_comparison")
    FASTER = module("fasterrcnn_adapter")
    SUMMARY = module("summarize_comparison")


class ComparisonTests(unittest.TestCase):
    def test_fixed_settings_are_unchanged(self):
        old = json.loads((SCRIPTS.parent / "docs/comparison_cv_audit.json").read_text(encoding="utf-8"))
        tree = ast.parse((SCRIPTS / "train.py").read_text(encoding="utf-8"))
        args = next(
            n.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "train_args" for t in n.targets)
        )
        actual = {
            k.value: ast.literal_eval(v)
            for k, v in zip(args.keys, args.values)
            if isinstance(v, (ast.Constant, ast.List, ast.Dict))
        }
        self.assertEqual(actual, old["original_fixed_train_args"])
        with patch.object(sys, "argv", ["train.py", "--data", "fold0"]):
            defaults = TRAIN.parse_args()
        for key in ("epochs", "batch", "imgsz", "lr0", "device"):
            self.assertEqual(getattr(defaults, key), old["original_cli_defaults"][key])
        self.assertEqual(defaults.workers, old["original_cli_defaults"]["train_workers"])

    def test_matrix_is_full_cartesian_product(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "plan.json"
            with patch.object(sys, "argv", ["run_comparison.py", "--plan-only", "--plan-output", str(output)]):
                MATRIX.main()
            rows = json.loads(output.read_text())
            self.assertEqual(len(rows), 45)
            self.assertEqual(
                {(r["fold"], r["seed"], r["model"]) for r in rows},
                {(f, s, m) for f in ("fold0", "fold1", "fold2") for s in (42, 123, 88) for m in COMMON.MODEL_LABELS},
            )
            for row in rows:
                cmd = row["command"]
                self.assertEqual(cmd[cmd.index("--workers") + 1], "4")
                self.assertEqual(cmd[cmd.index("--epochs") + 1], "60")
                self.assertNotIn("--run", cmd)

    def test_summary_ignores_historical_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "compare_master_day_seed0").mkdir()
            report = SUMMARY.summarize(root, root / "summary")
            self.assertEqual(report["completed_runs"], 0)
            self.assertEqual(len(report["missing_runs"]), 45)

    def test_conversion_and_detection_metrics(self):
        import torch

        COMMON.load_local_ultralytics()
        row = {
            "img": torch.zeros(3, 32, 64, dtype=torch.uint8),
            "bboxes": torch.tensor([[0.5, 0.5, 0.5, 0.5]]),
            "cls": torch.tensor([[0.0]]),
            "im_file": "test.jpg",
        }
        images, targets = FASTER.convert_batch([row], torch.device("cpu"))
        self.assertEqual(tuple(images[0].shape), (3, 32, 64))
        self.assertEqual(targets[0]["boxes"].tolist(), [[16.0, 8.0, 48.0, 24.0]])
        self.assertEqual(targets[0]["labels"].tolist(), [1])
        empty = {**row, "bboxes": torch.empty((0, 4)), "cls": torch.empty((0, 1))}
        _, negatives = FASTER.convert_batch([empty], torch.device("cpu"))
        self.assertEqual(tuple(negatives[0]["boxes"].shape), (0, 4))

        class Detector(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.roi_heads = SimpleNamespace()

            def forward(self, batch):
                return [
                    {"boxes": targets[0]["boxes"], "labels": torch.tensor([1]), "scores": torch.tensor([0.99])}
                    for _ in batch
                ]

        metrics = FASTER.evaluate(Detector(), [[row], [empty]], {0: "deer"}, torch.device("cpu"))
        self.assertGreater(metrics["metrics/mAP50(B)"], 0.9)
        self.assertGreater(metrics["metrics/mAP50-95(B)"], 0.9)

    def test_pretrained_model_loading_is_strict_and_resets_only_predictor(self):
        import torch
        from torchvision.models.detection import FasterRCNN
        from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
        from torchvision.ops.misc import FrozenBatchNorm2d

        original = FasterRCNN(
            resnet_fpn_backbone(
                backbone_name="resnet50", weights=None, norm_layer=FrozenBatchNorm2d, trainable_layers=5
            ),
            num_classes=91,
        )
        state = original.state_dict()
        with patch.object(torch, "load", return_value=state), patch.object(
            FASTER, "sha256", return_value="258fb6c6" + "0" * 56
        ):
            detector = FASTER.build_model(Path("synthetic_COCO_state.pth"), 64)
        self.assertEqual(detector.roi_heads.box_predictor.cls_score.out_features, 2)
        self.assertTrue(torch.equal(detector.backbone.body.conv1.weight, original.backbone.body.conv1.weight))
        self.assertTrue(all(p.requires_grad for p in detector.parameters()))
        # Verify both the native torchvision training loss and inference paths.
        torch.set_num_threads(2)
        detector.train()
        losses = detector(
            [torch.rand(3, 64, 64)], [{"boxes": torch.tensor([[10.0, 10.0, 40.0, 40.0]]), "labels": torch.tensor([1])}]
        )
        self.assertTrue(all(torch.isfinite(v) for v in losses.values()))
        self.assertIn("loss_objectness", losses)
        sum(losses.values()).backward()
        detector.eval()
        with torch.inference_mode():
            outputs = detector([torch.rand(3, 64, 64)])
        self.assertEqual(len(outputs), 1)
        self.assertIn("boxes", outputs[0])

    def test_adapter_training_loop_saves_ema_and_provenance(self):
        import torch
        import yaml

        COMMON.load_local_ultralytics()
        row = {
            "img": torch.zeros(3, 32, 32, dtype=torch.uint8),
            "bboxes": torch.tensor([[0.5, 0.5, 0.5, 0.5]]),
            "cls": torch.tensor([[0.0]]),
            "im_file": "synthetic.jpg",
        }

        class Detector(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.5))
                self.roi_heads = SimpleNamespace()

            def forward(self, images, targets=None):
                if self.training:
                    return {"loss_classifier": self.weight.square()}
                return [
                    {
                        "boxes": torch.tensor([[8.0, 8.0, 24.0, 24.0]]),
                        "labels": torch.tensor([1]),
                        "scores": torch.tensor([0.99]),
                    }
                    for _ in images
                ]

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            weights = root / "synthetic.pth"
            weights.write_bytes(b"synthetic-only")
            data = {"names": {0: "deer"}}
            for split in ("train", "val", "test"):
                listing = root / f"{split}.txt"
                listing.write_text("synthetic.jpg\n")
                data[split] = str(listing)
            data_yaml = root / "data.yaml"
            data_yaml.write_text(yaml.safe_dump(data), encoding="utf-8")
            audit = json.loads((SCRIPTS.parent / "docs/comparison_cv_audit.json").read_text(encoding="utf-8"))
            settings = {
                **audit["original_fixed_train_args"],
                "data": str(data_yaml),
                "epochs": 1,
                "batch": 1,
                "imgsz": 32,
                "lr0": 5e-5,
                "device": "cpu",
                "workers": 0,
                "seed": 42,
                "project": str(root),
                "name": "synthetic_loop",
            }
            with patch.object(FASTER, "build_model", return_value=Detector()), patch.object(
                FASTER, "build_loader", return_value=[[row]]
            ):
                FASTER.train(weights, data_yaml, data, settings)
            saved = torch.load(root / "synthetic_loop/weights/best.pt", weights_only=True)
            self.assertEqual(saved["model_choice"], "fasterrcnn")
            self.assertEqual(saved["epoch"], 1)
            self.assertEqual(saved["names"], {0: "deer"})
            self.assertTrue((root / "synthetic_loop/run_manifest.json").is_file())

    def test_real_yolo_augmentation_loader_converts_targets(self):
        import torch
        from PIL import Image

        COMMON.load_local_ultralytics()
        from ultralytics.cfg import get_cfg

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "images").mkdir()
            (root / "labels").mkdir()
            paths = []
            for i in range(4):
                image = root / "images" / f"{i}.png"
                Image.new("RGB", (64, 48), (255, 20, 10)).save(image)
                (root / "labels" / f"{i}.txt").write_text("0 .5 .5 .4 .4\n" if i % 2 else "")
                paths.append(str(image))
            listing = root / "train.txt"
            listing.write_text("\n".join(paths), encoding="utf-8")
            data = {"names": {0: "deer"}, "train": str(listing), "val": str(listing)}
            cfg = get_cfg(
                overrides={"imgsz": 64, "batch": 2, "workers": 0, "seed": 42, "mosaic": 1.0, "copy_paste": 0.1}
            )
            for split, shuffle in (("train", True), ("val", False)):
                loader = FASTER.build_loader(data, split, cfg, shuffle=shuffle)
                batch = next(iter(loader))
                images, targets = FASTER.convert_batch(batch, torch.device("cpu"))
                self.assertEqual(len(images), 2)
                for image, target in zip(images, targets):
                    self.assertEqual(image.shape[0], 3)
                    self.assertTrue(torch.isfinite(image).all())
                    self.assertTrue((target["labels"] == 1).all())
                    self.assertTrue((target["boxes"][:, 2:] > target["boxes"][:, :2]).all())


if __name__ == "__main__":
    unittest.main()
