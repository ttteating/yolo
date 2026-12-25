# YOLOv8n + RDA

This experiment adds one single-scale Residual Deformable Attention block to each of the P3 and P4 detection paths. The RDA block reuses the repository's PyTorch implementation of `MSDeformAttn`, with one feature level, eight heads and four sampling points per head. Its offset initialization and bilinear sampling follow the official [Deformable DETR implementation](https://github.com/fundamentalvision/Deformable-DETR/tree/11169a60c33333af00a4849f1808023eba96a931/models/ops). Pixel-center reference coordinates use the same normalized `[0, 1]` convention as that implementation.

The split 42 / training seed 88 run reads `compare_yolov8n_split42_train88/run_manifest.json`, resolves its recorded `yolov8n.pt` checkpoint to `yolo_master_deer/weights/yolov8n.pt`, and checks the file SHA-256 against the baseline manifest before training. The checkpoint hash is `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`. The model loader uses the checkpoint EMA weights when available, matching Ultralytics' normal pretrained loading path.

The residual branches start with learnable scales of `1e-3`. This keeps the pretrained YOLOv8n prediction close to its original output while allowing the deformable attention and FFN branches to learn. The model config preserves the baseline backbone and PAN paths, routes the enhanced features from layers 22 and 23 to Detect, and keeps P5 connected directly from layer 21.

Run the split 42 / training seed 88 comparison in PowerShell:

```powershell
$dataRoot = 'C:/path/to/local/dataset'
python rda_yolov8n/train.py --split-seed 42 --seed 88 --data-root $dataRoot
```

Add `--dry-run` to exercise baseline checkpoint transfer and the configured trainer's synthetic forward and backward pass. Add `--device cpu` to run the dry run on CPU. Each run uses the existing baseline manifest, split hashes, and training arguments, and writes a separate manifest under `rda_yolov8n/runs/official_init`.

Run the paired nine-group comparison with:

```powershell
foreach ($split in 42, 88, 123) {
  foreach ($seed in 88, 2026, 2027) {
    python rda_yolov8n/train.py --split-seed $split --seed $seed --data-root $dataRoot
    if ($LASTEXITCODE -ne 0) { throw "RDA failed for split $split seed $seed" }
  }
}
```
