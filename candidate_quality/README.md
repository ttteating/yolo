# Candidate Quality Branch for YOLOv8n

This directory contains an isolated Ultralytics source copy and focused tests for
the pre-NMS candidate-quality branch. The original project source is not modified.

## Train

Run training with this source copy first on `PYTHONPATH`, and set
`candidate_quality_loss_gain` to a positive value. The default
`candidate_quality_freeze_detector=True` trains only the quality head. Set it to
`False` to fine-tune the detector together with the quality head.

Example from PowerShell:

```powershell
$env:PYTHONPATH = 'D:\program\yolo-master\candidate_quality\source'
python -c "from ultralytics import YOLO; YOLO('D:\\program\\yolo-master\\yolo_master_deer\\weights\\yolov8n.pt').train(data='PATH_TO_DATA_YAML', epochs=50, candidate_quality_loss_gain=0.25)"
```

Use the resulting trained checkpoint for inference and set
`use_candidate_quality=True`. The unmodified official checkpoint has no trained
quality branch, so it remains usable with the default setting but cannot be used
for quality rescoring.

```powershell
python -c "from ultralytics import YOLO; YOLO('PATH_TO_TRAINED_BEST_PT').predict('PATH_TO_IMAGE', use_candidate_quality=True, candidate_quality_strength=0.5)"
```

## Focused tests

```powershell
$env:PYTHONPATH = 'D:\program\yolo-master\candidate_quality\source'
python -m unittest discover -s 'D:\program\yolo-master\candidate_quality\tests' -v
```
