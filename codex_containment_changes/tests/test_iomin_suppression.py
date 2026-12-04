"""Regression checks for optional containment suppression and native NMS compatibility."""

import pytest
import torch

from ultralytics.cfg import get_cfg
from ultralytics.utils.nms import iomin_suppression, non_max_suppression


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_nested_box_score_order_and_adjacent_objects(dtype):
    """Remove a nested low-score head while retaining a nearby genuine second animal."""
    boxes = torch.tensor([[0, 0, 1000, 1000], [100, 100, 300, 300], [900, 0, 1900, 1000]], dtype=dtype)
    classes = torch.zeros(3)
    assert set(iomin_suppression(boxes, torch.tensor([0.9, 0.8, 0.7]), classes).tolist()) == {0, 2}
    assert set(iomin_suppression(boxes, torch.tensor([0.8, 0.9, 0.7]), classes).tolist()) == {0, 2}


def test_area_priority_source_tie_break_and_raw_scores():
    """Prefer the global box on equal areas and leave each retained raw score unchanged."""
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0], [20.0, 0.0, 25.0, 10.0]])
    scores = torch.tensor([0.6, 0.9, 0.7])
    sources = torch.tensor([1, 0, 1])
    keep = iomin_suppression(boxes, scores, torch.zeros(3), sources=sources)
    assert keep.tolist() == [1, 0, 2]
    assert torch.allclose(scores[keep], torch.tensor([0.9, 0.6, 0.7]))


def test_iomin_threshold_includes_exact_boundary():
    """Treat a pair exactly at the configured containment threshold as a match."""
    boxes = torch.tensor([[0.0, 0.0, 100.0, 10.0], [92.0, 0.0, 102.0, 10.0]])
    keep = iomin_suppression(boxes, torch.tensor([0.6, 0.9]), torch.zeros(2), threshold=0.8)
    assert keep.tolist() == [0]


def test_class_isolation_strict_boundaries_and_empty():
    """Do not suppress different classes, equal-sized boxes, degenerate boxes or boundary pairs."""
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 2.0, 2.0]])
    assert iomin_suppression(boxes, torch.ones(2), torch.tensor([0, 1])).tolist() == [0, 1]
    assert iomin_suppression(boxes, torch.ones(2), torch.zeros(2), threshold=1.0).tolist() == [0]
    assert iomin_suppression(boxes, torch.ones(2), torch.zeros(2), area_ratio=0.04).tolist() == [0, 1]
    assert iomin_suppression(boxes[:0], torch.empty(0), torch.empty(0)).shape == (0,)
    assert iomin_suppression(boxes[[0, 0]], torch.ones(2), torch.zeros(2)).tolist() == [0, 1]
    boxes[1] = 0
    assert iomin_suppression(boxes, torch.ones(2), torch.zeros(2)).tolist() == [0, 1]


@pytest.mark.parametrize("end2end", [False, True])
def test_optional_nms_and_kept_indices(end2end):
    """Keep feature indices aligned and preserve old NMS when the new switch is off."""
    xyxy = torch.tensor(
        [[0.0, 0.0, 100.0, 100.0, 0.9, 0], [10.0, 10.0, 30.0, 30.0, 0.8, 0], [200.0, 0.0, 300.0, 100.0, 0.7, 0]]
    )
    if end2end:
        raw = xyxy[None]
    else:
        raw = torch.tensor(
            [[[50.0, 20.0, 250.0], [50.0, 20.0, 50.0], [100.0, 20.0, 100.0], [100.0, 20.0, 100.0], [0.9, 0.8, 0.7]]]
        )
    legacy = non_max_suppression(raw.clone(), iou_thres=0.7, end2end=end2end, return_idxs=True)
    off = non_max_suppression(raw.clone(), iou_thres=0.7, end2end=end2end, return_idxs=True, use_iomin_suppress=False)
    on = non_max_suppression(raw.clone(), iou_thres=0.7, end2end=end2end, return_idxs=True, use_iomin_suppress=True)
    assert torch.equal(legacy[0][0], off[0][0])
    assert torch.equal(legacy[1][0], off[1][0])
    assert on[1][0].tolist() == [0, 2]
    assert torch.allclose(on[0][0], xyxy[[0, 2]])


def test_configuration_and_obb_rejection():
    """Validate opt-in config and reject unsupported rotated geometry instead of silently corrupting it."""
    assert get_cfg().use_iomin_suppress is False
    assert get_cfg().iomin_threshold == pytest.approx(0.85)
    with pytest.raises(ValueError):
        get_cfg(overrides={"iomin_threshold": 1.1})
    with pytest.raises(TypeError):
        get_cfg(overrides={"use_iomin_suppress": "False"})
    with pytest.raises(ValueError, match="axis-aligned"):
        non_max_suppression(torch.empty(1, 6, 6), rotated=True, use_iomin_suppress=True)
    with pytest.raises(ValueError):
        iomin_suppression(torch.empty(0, 4), torch.empty(0), torch.empty(0), threshold=float("nan"))
