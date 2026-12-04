"""Shared SA VPE encoding and prompt-bank utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ultralytics.data.augment import LetterBox

CLASS_NAMES = ("whole", "part_head", "part_ear", "part_leg", "part_half", "other_part")


def load_image(path: str | Path) -> np.ndarray:
    """Read an image as RGB uint8."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class SAVPEEncoder:
    """Encode image regions with a released YOLOE SAVPE model."""

    def __init__(self, model: Any, imgsz: int = 640, device: str = "") -> None:
        self.wrapper = model
        self.model = model.model
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device).eval()
        stride = int(self.model.stride.max())
        self.letterbox = LetterBox((imgsz, imgsz), auto=False, stride=stride)
        self.imgsz = imgsz

    def _prepare(self, image: np.ndarray, bbox: Sequence[float]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Letterbox an image and convert its bbox into a prompt mask."""
        height, width = image.shape[:2]
        resized = self.letterbox(image=image)
        target_h, target_w = resized.shape[:2]
        gain = min(target_h / height, target_w / width)
        pad_x = (target_w - round(width * gain)) / 2 - 0.1
        pad_y = (target_h - round(height * gain)) / 2 - 0.1
        box = np.asarray(bbox, dtype=np.float32).copy()
        box[0::2] = box[0::2] * gain + pad_x
        box[1::2] = box[1::2] * gain + pad_y
        mask_h, mask_w = int(target_h / 8), int(target_w / 8)
        mask_box = torch.from_numpy(box[None, :] / 8)
        x1, y1, x2, y2 = torch.chunk(mask_box[:, :, None], 4, 1)
        rows = torch.arange(mask_w)[None, None, :]
        columns = torch.arange(mask_h)[None, :, None]
        visuals = ((rows >= x1) & (rows < x2) & (columns >= y1) & (columns < y2)).float()
        tensor = torch.from_numpy(resized.transpose(2, 0, 1)).float().div_(255).unsqueeze(0).to(self.device)
        return tensor, visuals.unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def encode(self, image: np.ndarray, bbox: Sequence[float]) -> torch.Tensor:
        """Return one L2-normalized embedding for an RGB image and xyxy bbox."""
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("image must have shape HxWx3")
        tensor, visual = self._prepare(image, bbox)
        embedding = self.wrapper.get_visual_pe(tensor, visual)
        return F.normalize(embedding[0, 0].float(), dim=0)


def aggregate_prompt_embeddings(
    encoder: SAVPEEncoder, entries: Iterable[Mapping[str, Any]], class_count: int = 6
) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, Any]]]:
    """Encode prompts, average each class, and L2-normalize class centroids."""
    sums: List[torch.Tensor | None] = [None] * class_count
    counts = torch.zeros(class_count, dtype=torch.long)
    samples: List[Dict[str, Any]] = []
    for entry in entries:
        class_index = int(entry["cls_index"])
        if not 0 <= class_index < class_count:
            raise ValueError(f"cls_index must be in [0, {class_count}), got {class_index}")
        image = load_image(entry["image"])
        embedding = encoder.encode(image, entry["bbox"]).cpu()
        sums[class_index] = embedding if sums[class_index] is None else sums[class_index] + embedding
        counts[class_index] += 1
        samples.append({"class_index": class_index, "embedding": embedding})
    if any(value is None for value in sums):
        missing = [str(i) for i, value in enumerate(sums) if value is None]
        raise ValueError(f"No prompts found for classes: {', '.join(missing)}")
    centroids = torch.stack([value / counts[index].float() for index, value in enumerate(sums)])
    return F.normalize(centroids, dim=1), counts, samples


def similarity_report(samples: Sequence[Mapping[str, Any]], centroids: torch.Tensor) -> Dict[str, Any]:
    """Build within-class and whole-versus-part cosine similarity summaries."""
    by_class: Dict[int, List[torch.Tensor]] = {index: [] for index in range(len(centroids))}
    for sample in samples:
        by_class[int(sample["class_index"])].append(sample["embedding"])
    matrix = torch.zeros(len(centroids), len(centroids))
    for left in range(len(centroids)):
        for right in range(len(centroids)):
            if by_class[left] and by_class[right]:
                values = torch.stack(by_class[left]) @ torch.stack(by_class[right]).T
                matrix[left, right] = values.mean()
    whole = by_class[0]
    part_values = torch.cat([torch.stack(by_class[index]) @ torch.stack(whole).T for index in range(1, len(centroids))])
    within_values = torch.stack(whole) @ torch.stack(whole).T
    return {
        "class_names": list(CLASS_NAMES[: len(centroids)]),
        "mean_similarity_matrix": matrix.tolist(),
        "whole_within_mean": float(within_values.mean()),
        "whole_part_mean": float(part_values.mean()),
        "whole_within_minus_whole_part": float(within_values.mean() - part_values.mean()),
        "linearly_separable_by_centroid": bool(matrix[0, 0] > matrix[0, 1:].max()),
    }
