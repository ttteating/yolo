"""CPU checks using synthetic source weights, without downloading pretrained files."""

import os
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import contextlib
import io
import json
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "YOLO-Master"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import torch
from ultralytics.cfg import DEFAULT_CFG_DICT
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import YAML
from ultralytics.utils.torch_utils import init_seeds

from experiment_runtime import BASE_CONFIG, MOE_LAYERS, build_model, mapped_key, mapped_layer, validate_source
from experiment_results import BestEpochRecorder, METRICS
from train import build_parser, prepare
import train as entry


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cfg = YAML.load(BASE_CONFIG)
        cfg["scale"] = "n"
        cls.source = DetectionModel(cfg, nc=80, verbose=False)
        cls.source.yaml["yaml_file"] = "yolov8n.yaml"

    def test_configuration_matrix(self):
        parser = build_parser()
        for data in ("day", "night", "mixed"):
            for experiment in ("baseline", "moe", "moe_aux"):
                *_, kwargs = prepare(parser.parse_args([
                    "--data", data, "--experiment", experiment, "--epochs", "3",
                ]))
                self.assertEqual(kwargs["epochs"], 3)
                self.assertEqual(kwargs["moe_aux_gain"], 1.0 if experiment == "moe_aux" else 0.0)
                self.assertEqual(kwargs["save_period"], -1)

    def test_source_without_yaml_filename(self):
        from copy import deepcopy
        source = deepcopy(self.source)
        source.yaml.pop("yaml_file", None)
        validate_source(source)
        model, report = build_model(source, "baseline", 1, 42)
        self.assertEqual(model.model[-1].nc, 1)
        self.assertGreater(report["loaded_pretrained_tensors"], 0)
        source.yaml["backbone"][0][3][0] = 128
        with self.assertRaisesRegex(ValueError, "standard YOLOv8"):
            validate_source(source)

    def test_report_uses_validator_quantize(self):
        from ultralytics.cfg import get_cfg
        validator_args = get_cfg()
        self.assertFalse(hasattr(validator_args, "half"))
        trainer = SimpleNamespace(
            epoch=0, fitness=0.5, best_fitness=0.5, device=torch.device("cpu"),
            args=SimpleNamespace(imgsz=640),
            metrics={key: 0.5 for key in METRICS.values()},
            validator=SimpleNamespace(args=validator_args, speed={"inference": 2.5},
                                      dataloader=SimpleNamespace(batch_size=2)),
        )
        recorder = BestEpochRecorder()
        for precision, expected in ((None, False), (16, True)):
            validator_args.quantize = precision
            recorder(trainer)
            self.assertEqual(recorder.speed_context["half"], expected)
            self.assertEqual(recorder.best["推理速度(ms/张)"], 2.5)
        with tempfile.TemporaryDirectory() as temporary:
            trainer.save_dir = temporary
            recorder.parameters, recorder.elapsed = 123, 60.0
            with contextlib.redirect_stdout(io.StringIO()):
                recorder.save(trainer, dict(experiment="baseline", data="day", seed=42, epochs=1))
            report = json.loads((Path(temporary) / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(report["speed_context"]["half"])
            self.assertEqual(report["row"]["参数量"], 123)
            self.assertTrue((Path(temporary) / "summary.csv").is_file())

    def test_shared_weights_and_initialization(self):
        base, _ = build_model(self.source, "baseline", 1, 42)
        moe, report = build_model(self.source, "moe", 1, 42)
        aux, _ = build_model(self.source, "moe_aux", 1, 42)
        self.assertEqual(report["shared_tensors_verified"], len(base.state_dict()))
        for key, value in base.state_dict().items():
            self.assertTrue(torch.equal(value, moe.state_dict()[mapped_key(key)]), key)
        for key, value in moe.state_dict().items():
            self.assertTrue(torch.equal(value, aux.state_dict()[key]), key)
        for i, block in enumerate(base.model):
            other = moe.model[mapped_layer(i)]
            self.assertIs(type(block), type(other))
        self.assertGreater(len(report["random_classification_tensors"]), 0)

    def test_backbone_positions_and_feature_shapes(self):
        """Ensure all four enhanced backbone stages feed the retained YOLOv8 graph."""
        from ultralytics.nn.modules.moe.modules import ES_MOE
        model, report = build_model(self.source, "moe", 1, 42)
        self.assertEqual(report["inserted_layers"], [3, 6, 9, 12])
        self.assertEqual(model.model[-1].f, [19, 22, 25])
        self.assertEqual(model.model[15].f, [-1, 9])
        self.assertEqual(model.model[18].f, [-1, 6])
        self.assertEqual(model.model[24].f, [-1, 13])
        self.assertEqual([i for i, block in enumerate(model.model) if isinstance(block, ES_MOE)], list(MOE_LAYERS))
        for index in MOE_LAYERS:
            block = model.model[index]
            self.assertEqual(block.num_experts, 4)
            self.assertEqual(block.top_k, 2)
            self.assertFalse(block.use_sparse_inference)
            self.assertEqual([expert.conv.depthwise.kernel_size[0] for expert in block.experts], [3, 5, 7, 9])
        shapes = {}
        def capture(index):
            def hook(module, inputs, output):
                shapes[index] = tuple(output.shape)
                self.assertEqual(tuple(inputs[0].shape), tuple(output.shape))
            return hook
        handles = [model.model[index].register_forward_hook(capture(index)) for index in MOE_LAYERS]
        try:
            model.eval()
            with torch.no_grad():
                model(torch.rand(2, 3, 64, 64))
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(shapes, {3: (2, 32, 16, 16), 6: (2, 64, 8, 8),
                                  9: (2, 128, 4, 4), 12: (2, 256, 2, 2)})

    def test_repository_esmoe_routing_and_dispatch(self):
        """Verify actual expert calls and outputs, not just constructor settings."""
        from ultralytics.nn.modules.moe.modules import ES_MOE
        block = ES_MOE(16, 16, dynamic_threshold=0.4, use_sparse_inference=False)
        # Both samples select experts 0 and 1; the second is below the optional
        # sparse threshold. Dense evaluation deliberately retains both weights.
        with torch.no_grad():
            block.routing.routing_network[-1].weight.zero_()
            block.routing.routing_network[-1].bias.copy_(torch.tensor([2.0, 1.0, -1.0, -2.0]))
        x = torch.rand(2, 16, 8, 8)
        block.train()
        weights = block.routing(x)
        self.assertTrue(((weights > 0).sum(dim=1) == 2).all())
        torch.testing.assert_close(weights.sum(dim=1), torch.ones_like(weights[:, 0]))
        weights[:, 0].sum().backward()
        self.assertGreater(block.routing.routing_network[-1].bias.grad[:2].abs().sum().item(), 0)
        calls = [0] * 4
        def count(index):
            def hook(*args):
                calls[index] += 1
            return hook
        handles = [expert.register_forward_hook(count(i)) for i, expert in enumerate(block.experts)]
        try:
            block.eval()
            with torch.no_grad():
                dense = block(x)
                self.assertEqual(calls, [1, 1, 1, 1])
                # Sparse machinery is unchanged and agrees when threshold
                # pruning is disabled; deployment with threshold is a separate protocol.
                block.use_sparse_inference = True
                block.dynamic_threshold = 0.0
                calls[:] = [0] * 4
                sparse = block(x)
                self.assertEqual(calls, [1, 1, 0, 0])
            torch.testing.assert_close(dense, sparse, rtol=1e-5, atol=1e-6)
        finally:
            for handle in handles:
                handle.remove()

    def test_loss_switch_and_detection_gradients(self):
        batch = {
            "img": torch.rand(2, 3, 64, 64),
            "batch_idx": torch.tensor([0, 1]),
            "cls": torch.zeros(2, 1),
            "bboxes": torch.tensor([[0.5, 0.5, 0.4, 0.4], [0.4, 0.5, 0.3, 0.3]]),
        }
        native_items = None
        for experiment in ("moe", "moe_aux"):
            model, _ = build_model(self.source, experiment, 1, 42)
            args = dict(DEFAULT_CFG_DICT)
            args.update(moe_aux_gain=0.0 if experiment == "moe" else 1.0,
                        mot_aux_gain=0.0, moa_aux_gain=0.0, latent_aux_gain=0.0)
            model.args = SimpleNamespace(**args)
            model.train()
            init_seeds(123, deterministic=True)
            loss, items = model.loss(batch)
            self.assertTrue(torch.isfinite(loss).all())
            self.assertEqual(items.numel(), 4)
            if experiment == "moe":
                self.assertEqual(float(items[-1]), 0.0)
                native_items = items[:3].clone()
            else:
                self.assertGreater(float(items[-1]), 0.0)
                torch.testing.assert_close(native_items, items[:3], rtol=0, atol=0)
            loss.sum().backward()
            for index in MOE_LAYERS:
                routing_grads = [p.grad for p in model.model[index].routing.parameters() if p.grad is not None]
                expert_grads = [p.grad for p in model.model[index].experts.parameters() if p.grad is not None]
                self.assertTrue(any(torch.isfinite(g).all() and g.abs().sum() > 0 for g in routing_grads), index)
                self.assertTrue(any(torch.isfinite(g).all() and g.abs().sum() > 0 for g in expert_grads), index)

    def test_esmoe_checkpoint_reload(self):
        """Verify inference checkpoint IO without requiring a full training environment."""
        from ultralytics import YOLO
        model, report = build_model(self.source, "moe_aux", 1, 42)
        model.names = {0: "deer"}
        model.eval()
        image = torch.rand(2, 3, 64, 64)
        with torch.no_grad():
            expected = model(image)[0]
        with tempfile.TemporaryDirectory(prefix="deer_esmoe_reload_") as temporary:
            checkpoint = Path(temporary) / "esmoe.pt"
            torch.save({"model": model, "train_args": {"task": "detect"}}, checkpoint)
            restored = YOLO(str(checkpoint)).model.eval()
            self.assertEqual(restored.pretrained_report["architecture"], report["architecture"])
            for index in MOE_LAYERS:
                self.assertFalse(restored.model[index].use_sparse_inference)
            with torch.no_grad():
                torch.testing.assert_close(restored(image)[0], expected, rtol=0, atol=0)

    def test_full_training_and_saved_artifacts(self):
        """Run the real entry point for one CPU epoch in each experimental arm."""
        from PIL import Image
        import yaml

        with tempfile.TemporaryDirectory(prefix="deer_training_smoke_") as temporary:
            root = Path(temporary)
            for split in ("train", "val"):
                (root / "images" / split).mkdir(parents=True)
                (root / "labels" / split).mkdir(parents=True)
                for i in range(2):
                    Image.new("RGB", (64, 64), color=(80 + i * 60, 100, 120)).save(root / "images" / split / f"{i}.jpg")
                    (root / "labels" / split / f"{i}.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
            dataset = root / "data.yaml"
            dataset.write_text(yaml.safe_dump({"train": "images/train", "val": "images/val", "names": {0: "deer"}}))
            checkpoint = root / "synthetic_yolov8n.pt"
            torch.save({"model": self.source, "train_args": {"task": "detect"}}, checkpoint)
            common = entry.read_yaml(entry.DEFAULT_CONFIG)
            common.update(weights=str(checkpoint), project=str(root / "runs"), epochs=1, batch=2, imgsz=64,
                          device="cpu", workers=0, amp=False, plots=False, mosaic=0.0, close_mosaic=0)
            for experiment in ("baseline", "moe", "moe_aux"):
                config = root / f"{experiment}.yaml"
                common.update(experiment=experiment, name=experiment)
                config.write_text(yaml.safe_dump(common), encoding="utf-8")
                captured = io.StringIO()
                try:
                    with patch.dict(entry.DATASETS, {"day": dataset}), patch.object(sys, "argv", ["train.py", "--config", str(config)]), \
                            patch("ultralytics.data.utils.check_font", return_value=None), \
                            patch("ultralytics.utils.checks.check_pip_update_available", return_value=None), \
                            contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
                        entry.main()
                except Exception:
                    print(captured.getvalue()[-6000:])
                    raise
                destination = root / "runs" / experiment
                self.assertEqual({p.name for p in (destination / "weights").glob("*.pt")}, {"best.pt", "last.pt"})
                self.assertTrue((destination / "results.csv").is_file())
                self.assertTrue((destination / "model_source.yaml").is_file())
                report = json.loads((destination / "experiment.json").read_text(encoding="utf-8"))
                self.assertEqual(report["experiment"], experiment)
                self.assertGreater(report["pretrained_mapping"]["shared_tensors_verified"], 0)
                # Checkpoint must load for server-side inference after training.
                from ultralytics import YOLO
                restored = YOLO(str(destination / "weights/best.pt"))
                self.assertEqual(restored.model.model[-1].nc, 1)


if __name__ == "__main__":
    unittest.main()
