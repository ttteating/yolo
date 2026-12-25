"""Isolated OCDet center-supervision experiment for YOLOv8n+RST."""

from __future__ import annotations

from functools import wraps


def install_center_detect():
    """Register the custom head in the local Ultralytics model parser."""
    from rst_yolov8n.train import install_local_ultralytics

    install_local_ultralytics()
    from rst_yolov8n_ocdet.center_head import CenterDetect
    import ultralytics.nn.tasks as tasks

    tasks.CenterDetect = CenterDetect
    if getattr(tasks.parse_model, "_ocdet_center_registered", False):
        return

    original_parse_model = tasks.parse_model

    @wraps(original_parse_model)
    def parse_model_with_center_head(model_config, ch, verbose=True):
        has_center_head = any(
            row[-2] == "CenterDetect" for row in model_config["backbone"] + model_config["head"]
        )
        if not has_center_head:
            return original_parse_model(model_config, ch, verbose)

        original_detect = tasks.Detect
        tasks.Detect = CenterDetect
        try:
            return original_parse_model(model_config, ch, verbose)
        finally:
            tasks.Detect = original_detect

    parse_model_with_center_head._ocdet_center_registered = True
    tasks.parse_model = parse_model_with_center_head


__all__ = ("install_center_detect",)
