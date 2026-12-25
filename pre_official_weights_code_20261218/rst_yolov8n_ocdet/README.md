# YOLOv8n+RST with OCDet center supervision

The OCDet implementation lives in this folder. The existing `rst_yolov8n` package is imported for RST registration and shared training utilities.

Train the stride 8 P3 center branch from an RST checkpoint produced by the official-YOLOv8n-initialized RST experiment:

```powershell
python pre_official_weights_code_20261217/rst_yolov8n_ocdet/train_center.py --data path/to/deer.yaml --weights pre_official_weights_code_20261217/rst_yolov8n/runs/yolov8n_rst_split42_train2026/weights/best.pt --name rst_center_p3
```

The source RST checkpoint must have 25 top-level layers and the P3/P4 RST graph. Its adjacent `run_manifest.json` must identify an `yolov8n_rst` run, and the official YOLOv8n checkpoint hash plus RST model YAML hash are verified. The center branch is newly initialized, while the trained RST detector tensors are transferred and verified. Use `--center-stride 4` for the P2 ablation. The center loss starts at 0.02 and reaches 0.10 after five epochs.

This setup isolates the center heatmap contribution: the RST detector is already trained from the official YOLOv8n checkpoint, and the center branch is the added experiment variable. To evaluate the center branch's effect, compare this run with the matching RST checkpoint and the same training schedule without center supervision.

The center branch is disabled during ordinary inference. `export_center.py` can remove the unused center parameters from a trained checkpoint.
