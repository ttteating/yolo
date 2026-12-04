"""Evaluate a trained checkpoint on the held-out HBB test split."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from common import (
    DATASETS,
    MODEL_LABELS,
    OFFICIAL_SHA256,
    ROOT,
    load_dataset,
    load_local_ultralytics,
    sha256,
    validate_run_for_fold,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=DATASETS, required=True)
    parser.add_argument("--splits-root", type=Path)
    parser.add_argument("--model", choices=MODEL_LABELS, default="master")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    dataset_yaml, data = load_dataset(args.data, args.splits_root)
    weights = args.weights.expanduser().resolve()
    if not weights.is_file():
        raise FileNotFoundError(weights)
    if sha256(weights) != OFFICIAL_SHA256 and weights.name == "YOLO-Master-EsMoE-N.pt":
        raise ValueError("The file named YOLO-Master-EsMoE-N.pt does not match the official release checksum")
    run_manifest = validate_run_for_fold(weights, args.model, args.data, dataset_yaml)
    test_hash = run_manifest["split_hashes"]["test"]
    result_dir = weights.resolve().parent.parent / "test_evaluation"
    if args.model == "fasterrcnn":
        from fasterrcnn_adapter import evaluate_checkpoint

        result = evaluate_checkpoint(
            weights,
            data,
            {"device": args.device, "batch": args.batch, "imgsz": args.imgsz, "workers": args.workers, "split": "test"},
            result_dir,
        )
        evaluation = {
            "model": args.model,
            "fold": args.data,
            "split": "test",
            "weights": str(weights),
            "weights_sha256": sha256(weights),
            "fixed_test_sha256": test_hash,
            "metrics": result,
        }
        result_dir.mkdir(parents=True, exist_ok=True)
        (result_dir / "evaluation_manifest.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
        print(f"test mAP50-95: {result['metrics/mAP50-95(B)']:.6f}")
        print(f"test mAP50: {result['metrics/mAP50(B)']:.6f}")
        return
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runtime_config"))
    load_local_ultralytics()
    # Use a thread pool while creating the first label cache. This avoids the
    # Windows named-pipe restriction that can affect multiprocessing.pool in
    # restricted environments; validation itself still uses workers=0 by default.
    import ultralytics.data.dataset as dataset_module
    from ultralytics import YOLO

    class SequentialPool:
        """Small pool-compatible adapter for label-cache creation."""

        def __init__(self, *_args, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        @staticmethod
        def imap(iterable=None, *, func=None):
            function = func
            return map(function, iterable)

    dataset_module.ThreadPool = SequentialPool

    model = YOLO(str(weights), task="detect")
    metrics = model.val(
        data=str(dataset_yaml),
        split="test",
        device=args.device,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        project=str(result_dir),
        name="ultralytics",
        exist_ok=True,
        plots=True,
    )
    evaluation = {
        "model": args.model,
        "fold": args.data,
        "split": "test",
        "weights": str(weights),
        "weights_sha256": sha256(weights),
        "fixed_test_sha256": test_hash,
        "metrics": {k: float(v) for k, v in metrics.results_dict.items()},
    }
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / "evaluation_manifest.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    print(f"test mAP50-95: {metrics.box.map:.6f}")
    print(f"test mAP50: {metrics.box.map50:.6f}")


if __name__ == "__main__":
    main()
