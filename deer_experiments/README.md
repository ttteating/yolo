# deer_experiments — 林麝目标检测对比实验脚手架

本目录是**上一位同事**在官方 YOLO-Master 仓库之上搭建的"林麝单类检测"对比实验代码，与官方仓库本身解耦。

## 目录结构

```
deer_experiments/
├── configs/
│   ├── datasets/deer_{day,night,mixed}.yaml   # 林麝三场景数据（单类 0:deer）
│   ├── models/yolov8n-moe.yaml                # 同事自研的 YOLOv8n+ES_MOE 模型图
│   └── train/experiment.yaml                  # 训练超参总开关
├── scripts/
│   ├── train.py                  # 主训练入口（baseline / moe / moe_aux 三实验）
│   ├── experiment_runtime.py      # 权重从 yolov8n.pt 映射到 MoE 图
│   ├── paper_runtime.py          # 加载作者发布的 yolo12n / YOLO-Master-N 预训练权重
│   ├── run_moe_batch.py          # 5 组×3 seed 批量跑
│   ├── run_moe_tuning.py         # 学习率 / aux_gain 扫描
│   ├── run_paper_validation.py    # 论文原版权重对照
│   ├── run_rtdetr_batch.py / train_rtdetr.py  # RT-DETR-L 第三方基线
│   ├── summarize.py / summarize_all.py        # 结果汇总导出
│   ├── experiment_results.py      # 最佳 epoch 指标记录
│   └── test_*.py                  # 单元测试
├── dashboard/                    # 历史结果可视化 Web UI
│   └── data/experiments.csv       # 已跑出的结果（84KB）
└── weights/                      # 预训练权重占位（需自行下载 .pt）
```

## 运行依赖

- 上级目录 `D:\program\yolo-master\` 是官方 YOLO-Master 仓库。
- 必须先在上级目录安装官方包：
  ```powershell
  cd D:\program\yolo-master
  pip install -e .
  ```
- 预训练权重放到 `deer_experiments/weights/`：
  - `yolov8n.pt`（自研 MoE arm 的初始化）
  - `yolo12n.pt` 与 `YOLO-Master-EsMoE-N.pt`（论文对照 arm）
  - `rtdetr-l.pt`（RT-DETR 基线）
- 林麝数据放到 `deer_experiments/` 下按 `configs/datasets/deer_*.yaml` 里的相对路径。

## 路径注意（搬迁后需要改）

同事脚本原本假设自己在项目根目录的 `scripts/` 下，并期望官方仓库在 `ROOT/YOLO-Master/` 子目录。
搬迁到本目录后，以下硬编码需要相应调整：

| 文件 | 原行 | 应改为 |
|---|---|---|
| `scripts/train.py` | `FRAMEWORK = ROOT / "YOLO-Master"` | `FRAMEWORK = ROOT.parent`（上级目录即官方仓库根） |
| `scripts/experiment_runtime.py` | `BASE_CONFIG = ROOT / "YOLO-Master/ultralytics/cfg/models/v8/yolov8.yaml"` | `ROOT.parent / "ultralytics/cfg/models/v8/yolov8.yaml"` |
| `scripts/paper_runtime.py` | `CONFIGS[*] = ROOT / "YOLO-Master/ultralytics/cfg/models/..."` | `ROOT.parent / "ultralytics/cfg/models/..."` |

`ROOT = Path(__file__).resolve().parents[1]` 这一行**不用改**——它现在正好指向本目录 `deer_experiments/`。

## 三种实验臂

| experiment | 含义 |
|---|---|
| `baseline` | 纯 YOLOv8n 迁到单类 deer |
| `moe` | 自研 YOLOv8n+ES_MOE，负载均衡 aux 损失 **关闭**（aux_gain=0） |
| `moe_aux` | 同上，但 aux_gain=1.0，开启 GShard 负载均衡损失 |

论文对照 arm（`paper_baseline` / `paper_master`）走 `paper_runtime.py`，直接用作者发布权重微调，不经过上述映射。
