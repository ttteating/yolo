# 林麝：三折 × 三种子 × 五模型对比实验

先审查后改造的记录见 [docs/comparison_cv_audit.md](docs/comparison_cv_audit.md)。
当前入口替换旧 day/night/mixed 训练场景，使用最新 `video_aware_v2/2.0.1` 三折数据。

- 数据：fold0、fold1、fold2；每折 train/val/test=1961/281/561，包含随机划分的 95 张未知视频来源图片。
- 训练种子：42、123、88；每个 fold 都分别跑三个种子，不是每折只配一个种子。
- 模型：YOLO-Master EsMoE-N、YOLOv8n、YOLO11n、YOLO26n、Faster R-CNN ResNet50-FPN。
- 完整矩阵：3×3×5=45 次训练。数据划分种子仍为 20260717，不因训练 seed 改变。
- 三折 test 共享同一 `fixed_test/test.txt`；训练期验证仅使用 val。

## 参数保持范围

保留原训练脚本设置：epochs=60、patience=20、batch=8、imgsz=960、AdamW、lr0=5e-5、
lrf=.01、momentum=.9、weight_decay=.001、warmup_epochs=5、cos_lr=True、nbs=64、
freeze=0、dropout=0、amp=True、cache=False、box=7.5、cls=.5、dfl=0、moe_aux_gain=1.5、
mosaic=1、mixup=0、copy_paste=.1，以及原来的 save/val/plots 设置。
批量入口 workers=4，单模型入口 workers=8，均保留原值。Master 的 corrected dense validation callback 保留。
不修改 `../Ultralytics` 的模型定义、MoE 或官方训练实现。

Faster R-CNN 使用独立 torchvision 适配器。共享优化器数值、训练轮数、早停、分辨率、batch、
Ultralytics 数据增强与 AP 统计，使用本地 BaseTrainer 的 AdamW 分组、warmup、cosine、
梯度累积（nbs=64）、梯度裁剪和 EMA 策略。保留预训练 ImageNet 标准化与 FrozenBatchNorm2d。
COCO 整个检测器先严格加载，然后仅将 91 类预测层换成背景+林麝的两类预测层；所有参数张量可训练。
RPN/ROI 原生损失、proposal 设置及 Faster R-CNN 架构无法等价套用 box/cls/dfl/moe_aux_gain；
这些不适用项会明确记入 manifest，不能宣称五个模型的损失函数或预处理完全相同。
YOLO26 保持其官方原生 end-to-end 检测头，不改成 YOLOv8 检测头。

## 权重准备

在仓库根目录安装官方 checkout，并确保 torch 与 torchvision 版本匹配：

```bash
python -m pip install -e .
python yolo_master_deer/scripts/download_weights.py
```

官方权重：

| 模型 | 本地文件 | 来源 |
|---|---|---|
| Master | weights/YOLO-Master-EsMoE-N.pt | Tencent/YOLO-Master v26.02 |
| YOLOv8n | weights/yolov8n.pt | ultralytics/assets v8.3.0 |
| YOLO11n | weights/yolo11n.pt | ultralytics/assets v8.4.0 |
| YOLO26n | weights/yolo26n.pt | ultralytics/assets v8.4.0 |
| Faster R-CNN | weights/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth | download.pytorch.org，COCO_V1 |

可单独下载：`python yolo_master_deer/scripts/download_weights.py --models yolo11n yolo26n fasterrcnn`。
不使用 YAML 从零训练替代缺失 checkpoint。Master 完整 SHA256、Faster R-CNN 官方 SHA256 前缀校验，
其余权重记录完整 SHA256；YOLO 模型加载后还会检查其 backbone/head 与当前官方 YAML 对应。
若下载受限，可从下载脚本中的官方 URL 手动获取同名文件并放入 weights。

本次本机验证时 Master/YOLOv8n 权重已存在；GitHub TLS 握手和 PyTorch 文件下载均超时，
三个新增权重尚未下载完成，因此本机没有跑完 45 组就绪检查，也没有启动正式训练。
合成权重仅用于适配器单元测试，不会进入正式实验。

## 数据与运行

默认自动定位 `../deer_experiments/linshe_dataset/video_aware_v2_final`，无需硬编码 Windows 路径。
服务器需用之前的划分脚本在服务器重新生成清单（不能直接读取 Windows 绝对路径）：

```bash
python scripts/linshe_dataset/make_splits.py \
  --raw-root /data/linshe/day_plus --out-root /data/linshe/splits_v2 \
  --scene-map 'day_indoor=白天室内,day_outdoor=白天室外,night_indoor=夜晚室内,night_outdoor=夜晚室外' \
  --unparsed-policy random --test-seed 20260717 --base-seed 20260717 \
  --split-strategy video_aware_v2 --all-folds --materialize none

python yolo_master_deer/scripts/run_comparison.py --splits-root /data/linshe/splits_v2
python yolo_master_deer/scripts/run_comparison.py --splits-root /data/linshe/splits_v2 --run --device 0
```

默认只做 dry-run。所有任务先通过数据/权重存在性检查才会开始串行训练，任一失败即停止。
`--plan-only` 只导出矩阵，不宣称数据和权重就绪；45 组计划见 `docs/comparison_cv_plan.json`。
`--data fold0` 可只跑一折；`--models master yolov8n` 可只跑指定模型。
单组：

```bash
python yolo_master_deer/scripts/train.py --data fold0 --model fasterrcnn \
  --seed 42 --splits-root /data/linshe/splits_v2 --dry-run
```

Linux 也可 `export DEER_SPLITS_ROOT=/data/linshe/splits_v2`，PowerShell 可
`$env:DEER_SPLITS_ROOT='D:/.../video_aware_v2_final'`，供所有评估入口自动使用。
`--splits-root` 优先于环境变量。train.py 的其他覆盖参数仍可用；本次默认值未修改。
Faster R-CNN 每次任务支持单设备，不支持此适配器内的多 GPU DDP。

## 固定 test 评估与 baseline 比较

训练目录为 `runs/compare_<model>_foldN_seedS/`；不会覆盖旧 day/night/mixed 目录。
每组 `run_manifest.json` 记录初始化权重、SHA256、数据 YAML、train/val/test 清单哈希和训练参数。

```bash
python yolo_master_deer/scripts/evaluate_test_all.py \
  --splits-root /data/linshe/splits_v2 --device 0

python yolo_master_deer/scripts/summarize_comparison.py
```

批量评估只发现 `compare_<model>_foldN_seedS` run，并校验训练 manifest 的 fold、模型及 train/val/fixed-test 清单哈希。服务器生成的清单若含服务器绝对路径，可先运行 `scripts/rebase_test_paths.py` 生成本地评估用 test 清单；工具保留原始锁定划分，并验证 561 张图和标签、相对场景内路径成员不变。随后使用 `evaluate_test_all.py --rebased-test-root <本地重映射目录> --splits-root <原始 splits_v2>` 评估。结果 JSONL 会记录实际 `split` 和固定 test 哈希；`--split val` 的结果不会进入 test 汇总。单模型评估同样要求 checkpoint 有匹配的 `run_manifest.json`，并在 run 的 `test_evaluation/` 中保存评估 manifest。

逐个模型评估（Faster R-CNN 必须明确 `--model fasterrcnn`）：

```bash
python yolo_master_deer/scripts/evaluate_test.py --data fold0 --model fasterrcnn \
  --splits-root /data/linshe/splits_v2 \
  --weights yolo_master_deer/runs/compare_fasterrcnn_fold0_seed42/weights/best.pt
```

test_rerun/results.jsonl 记录逐模型固定 test 结果。
新汇总生成 comparison_summary.json、comparison_runs.csv、comparison_aggregates.csv，
统计每个 fold 内三个训练种子的均值/样本标准差，明确列出未完成任务；拒绝合并不同 test 哈希的 run。
旧 collect_comparison_metrics.py、build_comparison_table.py 和 Excel 保留为历史 day/night/mixed 报告工具，
不用于本次五模型三折统计。runs2 改进实验文件保留，当前基线入口不混入其后处理改动。

建议按 val 跨折/种子稳定性和资源成本选择 baseline，固定 test 留作最终报告；
共享 test 的九个分数并非九套独立测试样本，不应当据此声称独立测试集的统计显著性。
Faster R-CNN 的模型规模远大于 nano YOLO，报告应单列模型架构/规模，避免当作等体量比较。
Master 现有 dense validation callback 保留，不能据此声称 sparse 推理速度收益。

## 验证

```bash
python tests/test_deer_comparison_cv.py
```

检查原参数未变化、完整 45 组矩阵、历史结果隔离、空标签和类别偏移、AP 统计、
COCO 形状权重严格加载与预测层替换、原生 Faster R-CNN 前向/反向、合成训练循环和 EMA 权重保存。
真实新增预训练 checkpoint 的可加载性仍需下载完成后在目标环境确认。
