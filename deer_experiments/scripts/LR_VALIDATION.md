# 学习率筛选与 Aux 复验

在 phase6 根目录运行。脚本沿用 `scripts/train.py`，不改变专家初始化或模型结构。
默认只生成配置并检查数据路径，不开始训练。所有任务检查通过后才开始批量训练；失败即停止。

## 1. 六次筛选（日间，seed=42）

```sh
python scripts/run_lr_validation.py --dry-run
python scripts/run_lr_validation.py --run
```

YOLO 和当前四处插入的 MoE 各跑 `0.00005 / 0.0005 / 0.001`。
统一 AdamW、100 轮、beta1=0.937、beta2=0.999、weight_decay=0.0005、
warmup_epochs=3、warmup_bias_lr=0、lrf=0.01、线性衰减、关闭早停和自动 MoE 调度。
batch、图像尺寸、设备、增强等其余参数从 `configs/train/experiment.yaml` 读取，同批保持一致。
beta1 沿用历史结果表的 0.937；与当前默认配置中的 0.9 不同。

可传 `--device 0 --workers 4 --batch 16`；可用 `--lrs` 指定额外候选。
本轮将 warmup_bias_lr 从历史的 0.1 改为 0，因此历史结果只作参考。
筛选看验证集 mAP50–95 和 `results.csv` 中的损失/实际学习率曲线。
单 seed 只用于筛选；若两档接近，保留两档做复验，不以细小差值确定优胜。

## 2. 九次复验（每组 seed=1、42、88）

从筛选结果选定 YOLO 与 MoE 各自的学习率。下面数字只是命令示例：

```sh
python scripts/run_lr_validation.py --stage confirm --baseline-lr 0.00005 --moe-lr 0.0005 --dry-run
python scripts/run_lr_validation.py --stage confirm --baseline-lr 0.00005 --moe-lr 0.0005 --run
```

复验包含 YOLO、MoE、MoE+Aux。后两者使用相同学习率和结构，唯一实验差别是辅助损失开关
（关闭为 0，开启为 aux_gain=1）。同一 seed 的 MoE 与 MoE+Aux 有相同初始权重。
按 seed 配对比较验证集 mAP50–95，报告均值、标准差与三个配对差值。
学习率不同的 YOLO 对比用于比较各自调参后的效果，不解释为单一结构变量的因果效应。
确定配置后再用独立测试集评估。要验证跨场景泛化，应把同一个混合训练模型分别在日间、夜晚评估。

## 输出

每批创建新目录 `runs/lr_validation/<场景>_<阶段>_<时间>/`，保存：

- `configs/`：每个任务实际传入的完整配置。
- `plan.json`：配置清单、模型配置与构建代码指纹、执行状态。
- `training/`：各次训练记录和批量汇总 CSV（由现有 summarize.py 导出）。

每次训练仍保存 `pretrained_mapping.json`、`model_source.yaml`、`experiment.json` 和 `results.csv`。
`random_moe_tensors` 表示没有从 YOLO 迁移的状态项，其中 BN 的常量初始化项也包含在内，
不能把这个列表理解为“每个张量都随机生成”。

## 当前专家初始化

`EfficientExpertGroup` 的每个专家是 depthwise conv → pointwise conv → BN → SiLU。
四个专家的卷积核分别为 3、5、7、9；每个 MoE 有独立专家和路由器。
卷积使用 PyTorch 默认 `kaiming_uniform_(a=sqrt(5))`，等价于
`U(-1/sqrt(fan_in), 1/sqrt(fan_in))`，不是全零，也不是从 YOLO 克隆。
专家卷积没有 bias；路由器两个 1×1 卷积的 bias 使用默认均匀初始化。
BN 的可学习缩放初始化为 1、偏移为 0，running_mean=0、running_var=1。
框架只调整 BN eps/momentum，不重新初始化这些卷积。
固定种子控制随机序列；同一 seed、同一构建代码下，MoE 与 MoE+Aux 初始化一致。
不同核大小使专家无法直接逐张量复制原 YOLO 层；本轮先保持初始化不变。
