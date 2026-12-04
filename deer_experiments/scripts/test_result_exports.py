"""CPU-only report checks, without importing the training framework."""

import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiment_results import BestEpochRecorder, HEADERS, report_row
import summarize


class ReportTests(unittest.TestCase):
    def test_old_report_uses_its_own_metadata(self):
        report = {"row": {"实验模型": "YOLOv8n", "seed": 42}, "data": "night"}
        row = report_row(report, {"trainer_parameters": {"optimizer": "SGD", "lr0": 0.01}})
        self.assertEqual(row["optimizer"], "SGD")
        self.assertEqual(row["lr0"], 0.01)
        self.assertIsNone(row["actual_optimizer"])
        self.assertIsNone(report_row(report)["optimizer"])

    def test_save_and_aggregate_distinct_trials(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, optimizer in enumerate(("SGD", "AdamW")):
                destination = root / f"trial{index}"
                destination.mkdir()
                recorder = BestEpochRecorder()
                trainer = SimpleNamespace(
                    model=SimpleNamespace(parameters=lambda: []),
                    args=SimpleNamespace(optimizer=optimizer, lr0=0.001 + index, patience=20),
                    optimizer=type(optimizer, (), {})(), save_dir=destination, epoch=9,
                )
                recorder.start(trainer)
                # Verify the snapshot survives later argument changes.
                trainer.args.lr0 = 99
                recorder.best = {"best_epoch": 8, "precision": 0.8, "recall": 0.7,
                                 "map50": 0.75, "map50-95": 0.5}
                with patch("builtins.print"):
                    recorder.save(trainer, {"experiment": "baseline", "data": "night",
                                            "seed": 42, "epochs": 100})
                saved = json.loads((destination / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["row"]["lr0"], 0.001 + index)
                self.assertEqual(saved["row"]["actual_optimizer"], optimizer)
            with patch("sys.argv", ["summarize.py", "--project", str(root)]), patch("builtins.print"):
                summarize.main()
            with (root / "experiments_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, list(HEADERS))
                rows = list(reader)
            self.assertEqual(len(rows), 2)
            self.assertEqual([row["optimizer"] for row in rows], ["SGD", "AdamW"])
            self.assertNotEqual(rows[0]["run_dir"], rows[1]["run_dir"])


if __name__ == "__main__":
    unittest.main()
