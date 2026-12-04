# YOLOv8n RST experiment

This isolated variant adds one two-block RST to P3 and P4. It uses the local fork at `D:\program\yolo-master\Ultralytics` without editing the fork's model parser or modules.

Run a graph, checkpoint-transfer, and synthetic forward/backward check with:

```powershell
$env:YOLO_CONFIG_DIR = 'D:\program\RST'
python D:\program\yolo-master\rst_yolov8n\train.py `
  --data <split-data.yaml> `
  --weights <matching-baseline-best.pt> `
  --name rst_split123_train88_smoke `
  --dry-run --smoke-forward
```

Run fine-tuning by removing `--dry-run --smoke-forward` and setting the final run name. Use the baseline checkpoint paired by split and training seed. Keep the split YAML's train, validation, and test lists identical to the corresponding baseline manifest.

The trainer defaults match the YOLOv8n comparison protocol: AdamW, `lr0=5e-5`, 60 epochs, batch 8, image size 960, AMP, cosine schedule, five warmup epochs, weight decay 0.001, DFL loss weight 0.0, mosaic 1.0, close mosaic 10, copy-paste 0.1, horizontal flip 0.5, and scale 0.5. A one-epoch data smoke run can use `--epochs 1 --workers 0 --mosaic 0 --close-mosaic 0`; it is separate from the synthetic forward/backward check.
