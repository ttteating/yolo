# YOLOv8n+RST with OCDet center supervision

The OCDet implementation lives in this folder. The existing rst_yolov8n package is imported for RST registration and shared training utilities.

Train the stride 8 P3 center branch from an existing RST checkpoint by passing the dataset YAML, RST best.pt and a run name. The center loss starts at 0.02 and reaches 0.10 after five epochs. Use center stride 4 for the P2 ablation.

The center branch is disabled during ordinary inference. export_center.py can remove the unused center parameters from a trained checkpoint.
