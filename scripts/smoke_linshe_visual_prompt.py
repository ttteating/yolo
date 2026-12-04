"""Run a local positive/negative SA VPE smoke test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch

from ultralytics import YOLOE

from linshe_visual_prompt.core import SAVPEEncoder, aggregate_prompt_embeddings, load_image



def read_entries(path: Path) -> List[Dict[str, Any]]:
    """Read the prompt list from a JSON file."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    for key in ("pos_prompts", "neg_prompts", "prompts"):
        if key in payload:
            return list(payload[key])
    raise ValueError(f"No prompt list found in {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--positive-json", type=Path, required=True)
    parser.add_argument("--negative-json", type=Path, required=True)
    parser.add_argument("--device", default="")
    args = parser.parse_args()
    model = YOLOE(str(args.model), verbose=False)
    encoder = SAVPEEncoder(model, device=args.device)
    positive = read_entries(args.positive_json)[0]
    negative = read_entries(args.negative_json)[0]
    entries = read_entries(args.positive_json) + read_entries(args.negative_json)
    centroids, _, _ = aggregate_prompt_embeddings(encoder, entries)
    positive_similarity = encoder.encode(load_image(positive["image"]), positive["bbox"]) @ centroids.T
    negative_similarity = encoder.encode(load_image(negative["image"]), negative["bbox"]) @ centroids.T
    result = {
        "embedding_dim": int(centroids.shape[1]),
        "positive_top_class": int(positive_similarity.argmax()),
        "negative_top_class": int(negative_similarity.argmax()),
        "positive_similarities": positive_similarity.tolist(),
        "negative_similarities": negative_similarity.tolist(),
        "distinguishes_whole_part": bool(positive_similarity[0] > positive_similarity[1:].max()),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["distinguishes_whole_part"]:
        raise SystemExit("Smoke test did not separate the selected whole and part prompts")


if __name__ == "__main__":
    main()
