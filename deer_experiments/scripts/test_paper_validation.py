"""CPU transfer checks with synthetic checkpoints, without network or pretrained downloads."""

from copy import deepcopy
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import yaml

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "Ultralytics"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
sys.path.insert(0, str(ROOT / "YOLO-Master"))

import torch
from ultralytics.nn.tasks import DetectionModel
from ultralytics.nn.modules.moe.modules import ES_MOE
from ultralytics.utils import YAML
from paper_runtime import CONFIGS, build_model, dense_validation, validate_source
from run_paper_validation import build_parser, make_jobs, run_job
from train import DEFAULT_CONFIG, read_yaml


class PaperValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.sources = {}
        for name, path in CONFIGS.items():
            cfg = YAML.load(path)
            cfg.update(scale="n", end2end=False, reg_max=16)
            cls.sources[name] = DetectionModel(cfg, nc=80, verbose=False)

    def test_experts_and_router_are_transferred_exactly(self):
        source = deepcopy(self.sources["paper_master"])
        # Distinctive non-default values ensure random reconstruction cannot pass.
        with torch.no_grad():
            for layer in source.modules():
                if isinstance(layer, ES_MOE):
                    for parameter in layer.parameters():
                        parameter.fill_(0.123)
        target, report = build_model(source, "paper_master")
        self.assertEqual(report["esmoe_blocks"], 4)
        routed_prefixes = tuple(f"model.{i}." for i, layer in enumerate(target.model) if isinstance(layer, ES_MOE))
        tensors = {key: value for key, value in source.state_dict().items() if key.startswith(routed_prefixes)}
        self.assertTrue(tensors)
        self.assertTrue(all(torch.equal(target.state_dict()[key], value) for key, value in tensors.items()))
        self.assertTrue(all(key.startswith("model.25.cv3.") for key in report["random_classification_tensors"]))
        target.eval()
        with torch.no_grad():
            predictions = target(torch.zeros(1, 3, 64, 64))[0]
        self.assertTrue(torch.isfinite(predictions).all())

    def test_yolo12_single_class_transfer(self):
        model, report = build_model(self.sources["paper_baseline"], "paper_baseline")
        self.assertEqual(model.model[-1].nc, 1)
        self.assertEqual(report["esmoe_blocks"], 0)
        self.assertGreater(report["loaded_pretrained_tensors"], 0)

    def test_wrong_checkpoint_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "differs"):
            validate_source(self.sources["paper_baseline"], "paper_master")

    def test_missing_expert_is_rejected(self):
        broken = deepcopy(self.sources["paper_master"])
        first_conv = next(m for m in broken.model[3].experts[0].modules() if isinstance(m, torch.nn.Conv2d))
        del first_conv.weight
        with self.assertRaisesRegex(ValueError, "outside classification"):
            build_model(broken, "paper_master")

    def test_dense_validation_includes_ema(self):
        live = deepcopy(self.sources["paper_master"])
        ema = deepcopy(live)
        dense_validation(SimpleNamespace(model=live, ema=SimpleNamespace(ema=ema)))
        for model in (live, ema):
            self.assertTrue(all(not m.use_sparse_inference for m in model.modules() if isinstance(m, ES_MOE)))

    def test_plan_is_two_matched_runs(self):
        jobs = make_jobs(build_parser().parse_args([]), read_yaml(DEFAULT_CONFIG))
        self.assertEqual(len(jobs), 2)
        for key in ("seed", "data", "lr0", "optimizer", "epochs", "amp", "batch", "imgsz"):
            self.assertEqual(jobs[0][key], jobs[1][key])
        self.assertFalse(jobs[0]["amp"])
        self.assertNotEqual(jobs[0]["weights"], jobs[1]["weights"])

    def test_serialized_checkpoints_through_entry_point(self):
        jobs = make_jobs(build_parser().parse_args([]), read_yaml(DEFAULT_CONFIG))
        with tempfile.TemporaryDirectory() as directory:
            for job in jobs:
                weights = Path(directory) / f"{job['experiment']}.pt"
                torch.save({"model": deepcopy(self.sources[job["experiment"]]), "train_args": {}}, weights)
                job["weights"] = str(weights)
                config_path = Path(directory) / "job.yaml"
                config_path.write_text(yaml.safe_dump(job), encoding="utf-8")
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    run_job(config_path, check_only=True)
                self.assertIn('"weights_sha256"', output.getvalue())

    def test_seed_batch_preserves_training_settings(self):
        args = build_parser().parse_args(["--seeds", "88", "188", "--amp"])
        base = read_yaml(DEFAULT_CONFIG)
        jobs = make_jobs(args, base)
        self.assertEqual([(j["seed"], j["experiment"]) for j in jobs], [
            (88, "paper_baseline"), (88, "paper_master"),
            (188, "paper_baseline"), (188, "paper_master"),
        ])
        self.assertEqual(len({j["name"] for j in jobs}), 4)
        for seed, offset in ((88, 0), (188, 2)):
            single = make_jobs(build_parser().parse_args(["--seed", str(seed), "--amp"]), base)
            self.assertEqual(jobs[offset:offset + 2], single)
        self.assertTrue(all(j["epochs"] == 100 and j["amp"] for j in jobs))
        self.assertEqual(base, read_yaml(DEFAULT_CONFIG))

    def test_invalid_seed_batches_are_rejected(self):
        for seeds in (("88", "88"), ("88", "-1")):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                make_jobs(build_parser().parse_args(["--seeds", *seeds]), read_yaml(DEFAULT_CONFIG))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            build_parser().parse_args(["--seed", "88", "--seeds", "188"])

    def test_baseline_only_with_amp(self):
        args = build_parser().parse_args(["--models", "baseline", "--amp"])
        jobs = make_jobs(args, read_yaml(DEFAULT_CONFIG))
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["experiment"], "paper_baseline")
        self.assertTrue(jobs[0]["amp"])

    def test_legacy_router_indices_are_preserved(self):
        source = deepcopy(self.sources["paper_master"])
        for layer in source.modules():
            if isinstance(layer, ES_MOE):
                router = layer.routing.routing_network
                # Equivalent graph with final projection at index 3, not 2.
                layer.routing.routing_network = torch.nn.Sequential(
                    router[0], router[1], torch.nn.Identity(), router[2],
                )
        target, report = build_model(source, "paper_master")
        self.assertEqual(report["preserved_checkpoint_moe_layers"], [3, 6, 9, 12])
        self.assertGreater(report["verified_pretrained_moe_tensors"], 0)
        self.assertTrue(torch.equal(target.state_dict()["model.3.routing.routing_network.3.weight"],
                                    source.state_dict()["model.3.routing.routing_network.3.weight"]))
        target.eval()
        with torch.no_grad():
            self.assertTrue(torch.isfinite(target(torch.zeros(1, 3, 64, 64))[0]).all())


if __name__ == "__main__":
    unittest.main()
