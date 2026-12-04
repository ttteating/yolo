import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn

from ultralytics.cfg import get_cfg
from ultralytics.nn.modules.head import Detect
from ultralytics.utils.candidate_quality import adjust_candidate_scores, candidate_quality_targets
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.nms import non_max_suppression


class CandidateQualityTests(unittest.TestCase):
    def test_candidate_targets_use_best_ground_truth_iou(self):
        scores = torch.tensor([[[0.8], [0.9], [0.4], [0.3]]])
        boxes = torch.tensor([[[0, 0, 100, 100], [0, 0, 60, 80], [200, 200, 240, 240], [0, 0, 0, 0]]])
        targets = torch.tensor([[[0, 0, 100, 100], [0, 0, 0, 0]]], dtype=torch.float32)

        indices, quality = candidate_quality_targets(scores, boxes.float(), targets, topk=4)

        self.assertEqual(indices.tolist(), [[1, 0, 2, 3]])
        self.assertTrue(torch.allclose(quality, torch.tensor([[0.48, 1.0, 0.0, 0.0]])))

    def test_quality_adjustment_is_bounded_and_identity_at_zero(self):
        scores = torch.tensor([[0.8, 0.9]])
        quality = torch.tensor([[1.0, 0.0]])

        self.assertTrue(torch.equal(adjust_candidate_scores(scores, quality, 0.0), scores))
        self.assertTrue(torch.allclose(adjust_candidate_scores(scores, quality, 0.5), torch.tensor([[0.8, 0.45]])))
        with self.assertRaises(ValueError):
            adjust_candidate_scores(scores, quality, 1.1)

    def test_quality_rescore_happens_before_confidence_filtering(self):
        prediction = torch.tensor(
            [[[50.0, 30.0], [50.0, 30.0], [100.0, 40.0], [100.0, 40.0], [0.7, 0.9], [1.0, 0.0]]]
        )
        baseline = non_max_suppression(prediction.clone(), conf_thres=0.6, nc=1)
        rescored = non_max_suppression(
            prediction.clone(), conf_thres=0.6, nc=1, use_candidate_quality=True, candidate_quality_strength=0.5
        )

        self.assertEqual(baseline[0][:, 5].tolist(), [0.0, 0.0])
        self.assertAlmostEqual(float(rescored[0][0, 4]), 0.7, places=6)
        self.assertEqual(rescored[0][:, 5].tolist(), [0.0])

    def test_quality_head_trains_and_emits_per_anchor_logits(self):
        head = Detect(nc=1, reg_max=1, ch=(16, 32, 64))
        head.stride = torch.tensor([8.0, 16.0, 32.0])
        head.train_candidate_quality = True
        features = [torch.randn(1, channels, size, size) for channels, size in ((16, 8), (32, 4), (64, 2))]
        predictions = head(features)

        self.assertEqual(tuple(predictions["quality"].shape), (1, 1, 84))

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.ModuleList([head])
                self.args = SimpleNamespace(box=7.5, cls=0.5, dfl=0.0, candidate_quality_loss_gain=0.25)

        criterion = v8DetectionLoss(Model(), tal_topk=5)
        batch = {
            "batch_idx": torch.tensor([0.0]),
            "cls": torch.tensor([[0.0]]),
            "bboxes": torch.tensor([[0.5, 0.5, 0.25, 0.25]]),
        }

        loss, items = criterion(predictions, batch)
        loss.sum().backward()

        self.assertEqual(tuple(items.shape), (4,))
        self.assertGreater(float(items[3]), 0)
        self.assertIsNotNone(head.quality_head[0][-1].weight.grad)

    def test_legacy_checkpoint_without_quality_attributes_keeps_default_inference(self):
        head = Detect(nc=1, reg_max=1, ch=(16, 32, 64))
        head.stride = torch.tensor([8.0, 16.0, 32.0])
        del head.quality_head
        del head.emit_candidate_quality
        del head.train_candidate_quality
        head.eval()
        features = [torch.randn(1, channels, size, size) for channels, size in ((16, 8), (32, 4), (64, 2))]

        output = head(features)

        self.assertIsInstance(output, tuple)
        self.assertEqual(output[0].shape[1], 5)

    def test_quality_configuration_is_optional_and_validated(self):
        self.assertFalse(get_cfg().use_candidate_quality)
        self.assertEqual(get_cfg().candidate_quality_loss_gain, 0.0)
        self.assertTrue(get_cfg(overrides={"use_candidate_quality": True}).use_candidate_quality)
        with self.assertRaises(ValueError):
            get_cfg(overrides={"candidate_quality_strength": 1.5})


if __name__ == "__main__":
    unittest.main()
