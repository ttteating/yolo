# YOLOv8n + RST with OCDet center supervision

The P3 model trains the two RST modules and the OCDet heatmap branch together from the official YOLOv8n weights used by the matching baseline. The shared detector receives the same transferred tensors as YOLOv8n + RST. The new center layers keep the existing initialization and geometric heatmap target generation, with balanced continuous focal loss at stride 8. The center loss weight starts at 0.02 and reaches 0.10 at epoch 5.

```powershell
$dataRoot = 'C:/Users/Eattin/Downloads/data.rar/day_plus'
python rst_yolov8n_ocdet/train_center.py --split-seed 42 --seed 2026 --data-root $dataRoot
```

Add `--dry-run` to check transfer, detection inputs, heatmap dimensions and center-loss gradients. Use `--center-stride 4` for the separate P2 ablation. See the [RST experiment instructions](../rst_yolov8n/README.md) for the nine-group loop and manifest details.

The center branch is disabled during ordinary inference. To export its detection weights into a native RST checkpoint:

```powershell
python rst_yolov8n_ocdet/export_center.py --weights <run-directory>/weights/best.pt --output <run-directory>/weights/best-rst.pt
```
