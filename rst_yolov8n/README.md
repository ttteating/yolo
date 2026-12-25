# YOLOv8n + RST

This experiment inserts one two-block RST module on each of the P3 and P4 paths. Both RST variants read the matching YOLOv8n baseline's `run_manifest.json` and `args.yaml` under `yolo_master_deer/runs3/runs3_compare`. The official `yolo_master_deer/weights/yolov8n.pt` is verified against the baseline SHA-256 before loading. The script verifies the original train, validation and test list hashes before mapping the same entries to the local data root.

From the repository root, run the split 42 / training seed 2026 pair in PowerShell:

```powershell
$dataRoot = 'C:/Users/Eattin/Downloads/data.rar/day_plus'
python rst_yolov8n/train.py --split-seed 42 --seed 2026 --data-root $dataRoot
python rst_yolov8n_ocdet/train_center.py --split-seed 42 --seed 2026 --data-root $dataRoot
```

Use a local copy of `/root/autodl-tmp/data` for `$dataRoot`, preserving its scene directories, images and labels. Add `--dry-run` to verify path resolution, checkpoint transfer, and synthetic forward/backward at the configured image size. Add `--device cpu` to run that check on CPU. The normal training device, batch and other hyperparameters come from the baseline; an explicit device override and any worker changes are recorded.

To run the full nine paired groups:

```powershell
foreach ($split in 42, 88, 123) {
  foreach ($seed in 88, 2026, 2027) {
    python rst_yolov8n/train.py --split-seed $split --seed $seed --data-root $dataRoot
    if ($LASTEXITCODE -ne 0) { throw "RST failed for split $split seed $seed" }
    python rst_yolov8n_ocdet/train_center.py --split-seed $split --seed $seed --data-root $dataRoot
    if ($LASTEXITCODE -ne 0) { throw "OCDet failed for split $split seed $seed" }
  }
}
```

Each invocation reserves a unique directory under the corresponding project's `runs/official_init`. The run manifest records the baseline configuration, initialization checkpoint, original and local split hashes, transfer counts, untransferred tensors and initialization details. The one-class detection head uses native initialization for tensors whose shapes differ from the COCO head, as the baseline does. The RST and OCDet runs share the same initialized detector and RST tensors for a given seed.
