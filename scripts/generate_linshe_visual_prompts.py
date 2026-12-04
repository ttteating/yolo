"""Generate six-class SA VPE embeddings from linshe visual prompts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch

from ultralytics import YOLOE

from linshe_visual_prompt.core import CLASS_NAMES, SAVPEEncoder, aggregate_prompt_embeddings, similarity_report


def read_entries(path: Path) -> List[Dict[str, Any]]:
    """Read a prompt JSON and normalize its list field."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    for key in ("pos_prompts", "neg_prompts", "prompts"):
        if key in payload:
            return list(payload[key])
    raise ValueError(f"No prompt list found in {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True, help="YOLOE visual-prompt checkpoint")
    parser.add_argument("--positive-json", type=Path, required=True)
    parser.add_argument("--negative-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("visual_prompts.pt"))
    parser.add_argument("--report", type=Path, default=Path("visual_prompts_report.json"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="")
    args = parser.parse_args()

    entries = read_entries(args.positive_json) + read_entries(args.negative_json)
    model = YOLOE(str(args.model), verbose=False)
    encoder = SAVPEEncoder(model, imgsz=args.imgsz, device=args.device)
    embeddings, counts, samples = aggregate_prompt_embeddings(
        encoder, entries, class_count=len(CLASS_NAMES)
    )
    report = similarity_report(samples, embeddings)
    report.update(
        {"model": str(args.model), "imgsz": args.imgsz, "counts": counts.tolist(), "prompt_count": len(entries)}
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "embeddings": embeddings.cpu(),
            "class_names": list(CLASS_NAMES),
            "counts": counts,
            "model": str(args.model),
            "imgsz": args.imgsz,
        },
        args.output,
    )
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
