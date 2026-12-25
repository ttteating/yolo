# YOLOv8n HBS-only

This experiment keeps the standard YOLOv8n YAML and Detect inputs. Three `DNResBlock` modules are attached to the model and run only in the training loss forward. The GT mask comes from the augmented batch's normalized `xywh` boxes. Validation and prediction use the unmodified YOLOv8n forward path, matching the training-only HBS behavior described for SET.

Each smoother follows the SET `DNResBlock` structure with PyTorch's default convolution initialization. Its channel and spatial shape match the corresponding P3/8, P4/16 and P5/32 feature.

## Run

Pass the Linux data YAML for the selected split. The default checkpoint is `yolo_master_deer/weights/yolov8n.pt` inside the repository.

```bash
cd /root/autodl-tmp/yolo-master
python -m hbs_yolov8n.train \
  --data /root/autodl-tmp/linshe/splits_three_seeds/seed_123/data.yaml \
  --weights /root/autodl-tmp/yolo-master/yolo_master_deer/weights/yolov8n.pt \
  --seed 2026 --epochs 100 --patience 40 --device 0 \
  --name hbs_split123_seed2026_ep100
```

The run starts from the original YOLOv8n pretrained checkpoint and trains for up to 100 total epochs with patience 40. Other training settings match the selected baseline run, including batch 8, image size 960, AdamW, learning rate 5e-5, AMP, cosine schedule, loss weights, and augmentations. The output run is written under `hbs_yolov8n/runs`.

The existing 60-epoch checkpoints can be resumed with `--resume /path/to/last.pt`. Resuming changes the cosine schedule horizon, so use the command above for a clean 100-epoch comparison and use checkpoint resume only when continuing that specific run is the goal.

This folder implements HBS-only. It does not implement API. The HBS blocks are saved with the model checkpoint, while inference bypasses their forward computation.
