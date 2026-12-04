# RT-DETR-L 与现有 YOLO 对比

在 GPU 服务器项目根目录运行。新增入口 `scripts/train_rtdetr.py`，复用本项目的训练结果记录工具；不改原有 YOLO/MoE 训练入口。

## 准备

上传最新 `scripts/`，保留服务器中的 `YOLO-Master/`、`configs/`、`data/` 和待对比的 YOLO 运行目录。YOLO 目录必须包含 `summary.json`、`args.yaml`，建议同时保留 `experiment.json`；如果服务器目录与本地不同，命令中的目录换成服务器实际路径即可。

使用原来的服务器 Python/CUDA 环境，确保已安装本地框架及其依赖：

```bash
python -m pip install -e ./YOLO-Master
```

下载官方预训练权重，保存为 `weights/rtdetr-l.pt`：

```bash
mkdir -p weights
curl -fL --retry 3 https://github.com/ultralytics/assets/releases/download/v8.4.0/rtdetr-l.pt -o weights/rtdetr-l.pt
```

官方发布页：https://github.com/ultralytics/assets/releases/tag/v8.4.0

该版本 SHA256：`6de60b10d4bc566f00cda0f5b4d64afe4b66d48dc9695d2171effb7859d8e73f`。

## 运行一次

示例选取本地最新的夜间 seed42、60 轮 YOLO 基线。其最佳验证 mAP50 为 0.80918、mAP50-95 为 0.49193。若要比较其他已完成实验，替换 `--baseline-run` 即可，不用重新训练 YOLO。

```bash
# 查看计划，无需加载模型或 GPU
python scripts/train_rtdetr.py --baseline-run runs/yolov8/baseline_night_seed42_20261031_115522_885801 --dry-run

# 先做 1 轮流程检查，结果单独保存，不作为正式对比结论
python scripts/train_rtdetr.py --baseline-run runs/yolov8/baseline_night_seed42_20261031_115522_885801 --epochs 1

# 正式训练：继承所选基线的 60 轮、batch16、640 输入、seed42、夜间数据
python scripts/train_rtdetr.py --baseline-run runs/yolov8/baseline_night_seed42_20261031_115522_885801
```

若显存不足，可通过 `--batch 8` 减少批量，脚本会记录与 YOLO 的差异。正式结果与流程检查分开保存，互不覆盖。

## 对比口径

- 沿用所选 YOLO 实验的场景、轮数、batch、imgsz、seed 和已记录的数据增强参数；保持图片、标注及划分不变。脚本校验数据 YAML 哈希，但不校验全部图片内容。
- RT-DETR 使用 AdamW、lr0=0.0001、beta1=0.9、warmup_bias_lr=0；开启 AMP，以缩短训练时间并减少显存占用。关闭严格确定性以兼容其 grid_sample 反向计算。其余差异打印并保存，可用 `--lr0` 调整学习率。实际 AMP 状态由框架兼容性检查决定，并记录在 args.yaml 中。
- 这是不同完整模型及各自预训练权重之间的初步对比，参数量不同、原生检测损失不同；不能把差异全部归因于 Transformer。单个种子也不能证明稳定优劣。
- 模型通过框架根据数据集自动变为单类别。预训练分类输出尺寸不匹配的参数由框架初始化，使用已有 RT-DETR 训练器和损失，不套用 YOLOv8 损失。
- 指标均选训练期间验证集 mAP50-95 最佳轮次，并列取最后一轮，与现有汇总工具一致。没有独立测试集，不将验证精度称为测试精度。
- 每张图片耗时是验证批量下的前向耗时；只有显卡、实际验证 batch、精度、输入设置一致时才有直接可比性，且两种模型原生预处理可能不同。报告保留双方测速条件。

完成后在 `runs/rtdetr/rtdetr_l_场景_seed_时间/` 保存 `best.pt`/`last.pt`（位于 weights/）、`results.csv`、`summary.csv/json`、`comparison.csv/json`。其中 comparison 包含两行模型结果、指标差值、配置差异和测速条件；`same_epoch_budget=false` 表示实际轮数不同，包括 1 轮流程检查。

本地已检查配置继承、参数覆盖和错误基线拒绝。此前已完成 RT-DETR-L 的 CPU 随机输入前向检查；尚未在服务器完成真实预训练权重的端到端训练，此脚本不附带或编造 RT-DETR 精度。
