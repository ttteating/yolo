# YOLOv8n RST experiment

This isolated variant adds one two-block RST to P3 and P4. It uses the local Ultralytics fork without editing its parser or modules.

Before this conversation, the dry-run accepted a dataset YAML, a matching baseline best.pt, a run name and the dry-run/smoke-forward flags. Full training used the matching baseline checkpoint for each split and seed.

The trainer defaults matched the YOLOv8n comparison protocol: AdamW, learning rate 5e-5, 60 epochs, batch 8, image size 960, AMP, cosine schedule, five warmup epochs, weight decay 0.001, DFL weight 0.0, mosaic 1.0, close mosaic 10, copy-paste 0.1, horizontal flip 0.5 and scale 0.5.
