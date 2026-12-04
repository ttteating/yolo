# 对比实验参数清单

参数来源：`scripts/train.py` 的 `train_args`，以及 `scripts/run_comparison.py` 的默认批量参数。除每组训练种子外，45 组均使用相同参数；训练种子不会改变三折清单或固定测试集。

## 训练矩阵

| 项 | 当前值 |
|---|---|
| 场景/数据折 | `fold0`, `fold1`, `fold2` |
| 每折图片数 | train 1961, val 281, fixed test 561 |
| 每折场景顺序 | day_indoor, day_outdoor, night_indoor, night_outdoor |
| 训练种子 | 42, 123, 88；每个 fold 和每个模型都跑这三个 seed |
| 模型 | `master`, `yolov8n`, `yolo11n`, `yolo26n`, `fasterrcnn` |
| 任务数 | 3 folds × 3 seeds × 5 models = 45 |
| 初始化 | 每个模型从其指定预训练 checkpoint 初始化；缺失 checkpoint 会阻止任务启动 |
| 数据划分策略 | 已生成的 `video_aware_v2/2.0.1`；test_seed/base_seed 均为 20260717 |
| Fixed test SHA256 | `6fc04c48b3b74c9076d7ca24b410b8932acada2e4295e77282b209cd4e6655a4` |
| 训练次序 | fold → seed → model，串行；默认入口先对所有工作项做 dry-run |

## train.py 的训练参数

| 参数 | 值 |
|---|---:|
| epochs | 60 |
| patience | 20 |
| batch | 8 |
| imgsz | 960 |
| optimizer | AdamW |
| lr0 / lrf | 0.00005 / 0.01 |
| momentum | 0.9 |
| weight_decay | 0.001 |
| warmup_epochs | 5.0 |
| cos_lr | true |
| nbs | 64 |
| freeze | 0 |
| dropout | 0.0 |
| amp | true |
| cache | false |
| box / cls / dfl | 7.5 / 0.5 / 0.0 |
| moe_aux_gain | 1.5 |
| mosaic / mixup / copy_paste | 1.0 / 0.0 / 0.1 |
| pretrained / save / val / plots | true / true / true / true |
| exist_ok | false |

批量入口覆盖的 CLI 参数为 `epochs=60, batch=8, imgsz=960, lr0=5e-5, workers=4`；`device` 默认 `0`，`seed` 依次为 42、123、88。单模型 `train.py` 的 workers 默认 8，device 默认 `0`，seed 默认 42。Faster R-CNN 通过相同的 settings 接收这些数值，并使用自己的 adapter。

## 模型专属说明

Master 使用 `YOLO-Master-EsMoE-N.pt` 和原有 corrected dense validation callback。YOLOv8n、YOLO11n、YOLO26n 分别加载对应官方 nano 权重，并检查权重 backbone/head 与仓库模型 YAML 一致；YOLO26 的官方 end-to-end 结构保持原样。

Faster R-CNN 使用 torchvision ResNet50-FPN COCO_V1 全检测器权重，严格加载后将类别头从 91 类替换为 background+deer 两类；其余模型参数可训练。它复用 YOLODataset 增强、AdamW/lr0/weight decay/warmup/cosine/nbs 梯度累积/EMA/AMP/早停数值。COCO mean/std、FrozenBatchNorm、RPN/ROI 原生损失和 Faster R-CNN proposal 参数按架构保留。YOLO 的 box、cls、dfl、moe_aux_gain 对此适配器不适用，不会伪称这些 loss 数值已应用。

固定测试评估默认 `split=test, batch=8, imgsz=960, device=0, workers=0`；Ultralytics detection validator 使用 `conf=0.001, iou=0.7, max_det=300` 的仓库默认值。五种模型统一报告 P/R/mAP50/mAP50-95。比较时将 Faster R-CNN 作为不同规模和检测架构单独解读。
