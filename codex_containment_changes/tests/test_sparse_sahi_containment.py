"""Regression tests for containment handling in the Sparse SAHI merge path."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from ultralytics.engine.predictor import BasePredictor
from ultralytics.engine.results import Results


@pytest.mark.parametrize(
    ("enabled", "expected_count", "expected_sources"),
    [(False, 2, [0, 1]), (True, 1, [0])],
)
def test_sparse_sahi_containment_keeps_global_whole_box(enabled, expected_count, expected_sources):
    """Suppress a high-score nested slice part while retaining the whole global detection and raw score."""
    image = np.zeros((640, 640, 3), dtype=np.uint8)
    names = {0: "Moschus berezovskii"}
    global_result = Results(
        orig_img=image,
        path="global.jpg",
        names=names,
        boxes=torch.tensor([[50.0, 50.0, 350.0, 350.0, 0.6, 0.0]]),
    )
    slice_result = Results(
        orig_img=image,
        path="slice.jpg",
        names=names,
        boxes=torch.tensor([[100.0, 100.0, 200.0, 200.0, 0.9, 0.0]]),
    )

    predictor = object.__new__(BasePredictor)
    predictor.args = SimpleNamespace(
        slice_size=640,
        overlap_ratio=0.2,
        objectness_threshold=0.15,
        iou=0.7,
        use_iomin_suppress=enabled,
        iomin_threshold=0.85,
        iomin_area_ratio=0.4,
    )
    predictor.device = torch.device("cpu")
    predictor._pad_slice = Mock(side_effect=lambda crop, _height, _width: crop)
    predictor.preprocess = Mock(return_value=torch.zeros((1, 3, 640, 640)))
    predictor.inference = Mock(return_value=object())
    predictor.postprocess = Mock(return_value=[slice_result])
    predictor._perform_batched_nms = Mock(
        side_effect=lambda boxes, *_args: torch.arange(len(boxes), device=boxes.device)
    )

    result = predictor._run_sparse_sahi_single(image, global_result)

    assert len(result.boxes) == expected_count
    assert result.sparse_sahi_metadata["final_sources"] == expected_sources
    assert result.boxes.xyxy[0].tolist() == [50.0, 50.0, 350.0, 350.0]
    assert result.boxes.conf[0].item() == pytest.approx(0.6)
