"""Evaluate baseline detections and search the SA VPE suppression margin.

The script accepts a JSONL detection file so remote validation can export model
outputs once and run the identical filter locally or on the evaluation host.
Each line contains ``image``, ``boxes``, ``scores`` and ``classes`` arrays.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable

import torch

from ultralytics import YOLOE

from linshe_visual_prompt.core import SAVPEEncoder, load_image
from linshe_visual_prompt.filter import SAVPEFilter


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def evaluate(path: Path, detector: SAVPEFilter, margin: float, enabled: bool) -> Dict[str, float]:
    suppressed = 0
    gated_parts = 0
    total_detections = 0
    for record in iter_jsonl(path):
        image = load_image(record["image"])
        detector.margin = margin
        detector.enabled = enabled
        _, diagnostics = detector.filter_detections(
            image, record["boxes"], record["scores"], record["classes"]
        )
        total_detections += len(diagnostics["boxes"])
        suppressed += diagnostics["suppressed"]
        gated_parts += sum(
            item["spatial_gate"]
            for item in diagnostics["boxes"]
            if record["classes"][item["index"]] != 0
        )
    return {
        "margin": margin,
        "enabled": enabled,
        "suppressed": suppressed,
        "gated_part_detections": gated_parts,
        "suppression_rate": suppressed / gated_parts if gated_parts else 0.0,
        "detections": total_detections,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("filter_margin_search.json"))
    parser.add_argument("--device", default="")
    args = parser.parse_args()
    model = YOLOE(str(args.model), verbose=False)
    encoder = SAVPEEncoder(model, device=args.device)
    try:
        bank = torch.load(args.embeddings, map_location="cpu", weights_only=False)
    except TypeError:
        bank = torch.load(args.embeddings, map_location="cpu")
    detector = SAVPEFilter(encoder, bank["embeddings"])
    rows = [evaluate(args.detections, detector, margin, True) for margin in (0.0, 0.05, 0.1, 0.15)]
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
