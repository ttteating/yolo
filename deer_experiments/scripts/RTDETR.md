# RT-DETR 与现有林麝检测实验对比

本轮使用 RT-DETR-L 预训练模型，在现有单类别 `deer` 数据上微调。它由卷积骨干、混合编码器和 Transformer 解码器组成，检测损失使用原生分类、L1 和 GIoU，训练中的目标分配使用匈牙利匹配。模型依据：[Ultralytics 官方说明](https://docs.ultralytics.com/models/rtdetr/)。

## 搭建逻辑

1. **复用数据**：直接读取 `configs/datasets/deer_day/night/mixed.yaml`，使用原 YOLO 格式的标签，不转换、不重新划分数据。当前结果仍是验证集表现。
2. **读取实际对照**：每次明确指定一个已跑完的 YOLOv12n（也兼容 YOLOv8n）实验目录。从其中的 `args.yaml`、`summary.json`、`experiment.json` 读取种子、轮数、图像尺寸、batch 和增强参数，而不是取今天的默认配置。核对数据 YAML 哈希；不逐张核验图片和标签，因此数据内容仍须保持原样。
3. **迁移模型**：加载本地官方 `rtdetr-l.pt`，由框架将检测类别改成一个 `deer` 类，迁移形状兼容的预训练参数，分类相关的不兼容参数重新初始化。保留 RT-DETR 原生训练器、损失和验证流程。
4. **独立训练**：各个种子从同一份原始权重重新开始，以独立进程依次执行。继承基线的训练轮数，关闭早停。AdamW、lr0=0.0001、beta1=0.9 是本轮 RT-DETR 的试验起点，不能称为已调优的最佳设置。默认 AMP 关闭、deterministic=False：当前框架提示 RT-DETR 的匹配过程在 AMP 下可能产生 NaN，grid_sample 也有限制。保留随机种子，但 GPU 结果不保证逐位复现。
5. **统一记录**：用训练期间验证集 mAP50-95 选择最佳轮次，该轮的 P、R、mAP50、mAP50-95 一起记录。另记实际参数量、训练耗时和推理时间，保存权重哈希、设置差异及模型配置。多种子汇总同种子的模型差值、均值和样本标准差；单个种子的标准差留空。

RT-DETR-L 比现有 nano 模型大，预训练来源、损失和图像处理也有差异。这是完整检测模型的比较，不能把差值单独归因于 Transformer。AMP 和硬件不一致时，不直接用记录的速度判断哪个模型更快。

## 服务器准备

在项目根目录执行，沿用已配置好的 PyTorch/CUDA 环境：

```bash
python -m pip install -e ./YOLO-Master
```

从上面的官方模型页面下载 **RT-DETR-L 的 `rtdetr-l.pt`**，放到项目的 `weights/rtdetr-l.pt`。脚本要求本地文件，不会在缺少权重时启动训练。先结束当前 YOLO 任务，再运行 RT-DETR，避免争用 GPU。

## 单个种子

将命令里的 `已完成的YOLO基线目录` 替换成包含 `args.yaml`、`summary.json` 和 `experiment.json` 的目录。

```bash
# 只核对计划和数据，不要求存在权重、不创建输出目录
python scripts/run_rtdetr_batch.py --baseline-runs 已完成的YOLO基线目录 --dry-run

# 本地权重检查：单类别迁移及 CPU 640×640 前向，不训练
python scripts/run_rtdetr_batch.py --baseline-runs 已完成的YOLO基线目录 --check-model

# 正式训练；先自动执行上面的模型检查
python scripts/run_rtdetr_batch.py --baseline-runs 已完成的YOLO基线目录 --device 0 --run
```

本地已有 seed42 结果的计划检查示例（迁移到服务器后应使用服务器上的实际目录）：

```bash
python scripts/run_rtdetr_batch.py --baseline-runs runs/paper_validation/paper_validation/day_20261031_230810_587145/training/paper_baseline_day_seed42 --dry-run
```

## seed42、88、188 顺序训练

等待三个 YOLOv12n 基线完成，将三个目录依次传入：

```bash
nohup python -u scripts/run_rtdetr_batch.py \
  --baseline-runs seed42基线目录 seed88基线目录 seed188基线目录 \
  --device 0 --run > rtdetr_batch.log 2>&1 &
tail -f rtdetr_batch.log
```

不需要再次指定种子和轮数，脚本从对应的基线读取。一个批次要求同一场景、同一 YOLO 架构、相同训练配方，只允许种子不同；重复种子和未完成的基线会被拒绝。日间、夜间、混合场景分别建立批次。

若显存不足，可显式设置 `--batch 4` 或 `--batch 8`，它会作为实验差异记录。正式比较应明确报告这项差异；脚本不自动降 batch，也不自动跳过失败任务。失败立即停止，已经完成的结果保留；再次启动会新建批次，不自动续训。

默认结果目录为 `runs/rtdetr_batch/时间戳/`：

| 文件 | 用途 |
| --- | --- |
| `plan.json` | 输入目录、设置差异和任务状态 |
| `training/各次训练/weights/best.pt` | 各种子的最佳模型 |
| `training/各次训练/summary.csv` | RT-DETR 的精度、耗时、参数量、设置 |
| `training/各次训练/comparison.csv` | 同种子的 YOLO 与 RT-DETR 对照 |
| `training/各次训练/comparison.json` | 差值及速度测量条件 |
| `training/experiments_summary.csv` | 本批次已完成的 RT-DETR 汇总 |
| `paired_statistics.csv` | 已完成配对的精度均值、样本标准差及差值统计 |

## 本地验证

```bash
python -m unittest discover -s scripts -p test_rtdetr.py -v
```

测试覆盖配置继承、未完成基线和重复种子拒绝、数据哈希、非有限学习率、配对统计，以及合成 80 类模型向单类别模型迁移、前向、训练损失与反向梯度。合成模型测试不需要下载权重，不代表已验证官方权重的实际精度或服务器 GPU 训练。
