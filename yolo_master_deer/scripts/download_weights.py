"""Download the official YOLO-Master EsMoE-N pretrained checkpoint."""

from __future__ import annotations

import argparse
from urllib.request import urlopen

from common import MODEL_WEIGHTS, OFFICIAL_SHA256, WEIGHTS, YOLOV8_WEIGHTS, sha256

SOURCES = {
    WEIGHTS: (
        "https://github.com/Tencent/YOLO-Master/releases/download/YOLO-Master-v26.02/YOLO-Master-EsMoE-N.pt",
        OFFICIAL_SHA256,
    ),
    YOLOV8_WEIGHTS: ("https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt", None),
    MODEL_WEIGHTS["yolo11n"]: ("https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt", None),
    MODEL_WEIGHTS["yolo26n"]: ("https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt", None),
    MODEL_WEIGHTS["fasterrcnn"]: (
        "https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth",
        "258fb6c6",
    ),
}


def download(path, url: str, expected_hash: str | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size:
        actual_hash = sha256(path)
        if expected_hash is None or actual_hash.startswith(expected_hash):
            print(f"Checkpoint already exists: {path} (SHA-256 {actual_hash})")
            return
        raise ValueError(f"Existing checkpoint has the wrong checksum: {path}; move it aside explicitly")

    temporary = path.with_suffix(path.suffix + ".part")
    try:
        with urlopen(url, timeout=60) as response, temporary.open("wb") as output:
            while block := response.read(1024 * 1024):
                output.write(block)
        if not temporary.stat().st_size:
            raise RuntimeError(f"Downloaded checkpoint is empty: {path.name}")
        actual_hash = sha256(temporary)
        if expected_hash is not None and not actual_hash.startswith(expected_hash):
            raise RuntimeError(
                f"Checkpoint checksum mismatch for {path.name}: expected {expected_hash}, got {actual_hash}"
            )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Downloaded {path.name} (SHA-256 {actual_hash})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", choices=MODEL_WEIGHTS, nargs="+", default=list(MODEL_WEIGHTS))
    args = parser.parse_args()
    for model in args.models:
        path = MODEL_WEIGHTS[model]
        url, expected_hash = SOURCES[path]
        download(path, url, expected_hash)


if __name__ == "__main__":
    main()
