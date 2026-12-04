# 交给远程 AI 助手的操作指令

请在 Linux 训练服务器上完成林麝 5 模型 × 3 折 × 3 个种子的对比实验。严格按以下顺序执行；所有命令从 YOLO-Master 仓库根目录运行，使用当前仓库 `Ultralytics/` 官方代码，不要安装或导入其他同名 checkout。

## 目标和约束

- 原始数据：`/data`；划分输出：`/data/linshe/splits_v2`；训练输出：`yolo_master_deer/runs`。
- 用仓库 `scripts/linshe_dataset/make_splits.py` 生成或读取 `video_aware_v2/2.0.1`，选项 `--unparsed-policy random --test-seed 20260717 --base-seed 20260717 --all-folds --materialize none`。
- 如果 `/data/linshe/splits_v2/fixed_test/test_strategy.json` 已存在，先原样检查。不要手工编辑、覆盖或删除它。若策略、数据指纹或哈希不兼容，停止并报告；不要通过清理旧文件绕过保护。
- 三折必须使用同一个 `fixed_test/test.txt`。每折按四场景分层，train/val/test 总数为 1961/281/561。
- 模型为 `master yolov8n yolo11n yolo26n fasterrcnn`；每个 fold 分别跑训练 seeds `42 123 88`，完整 45 个任务。seed 是训练 seed，不参与数据重划分。
- 保持参数：epochs 60, patience 20, batch 8, imgsz 960, AdamW, lr0 5e-5, lrf .01, momentum .9, weight_decay .001, warmup_epochs 5, cos_lr true, nbs 64, freeze 0, dropout 0, amp true, cache false, box 7.5, cls .5, dfl 0, moe_aux_gain 1.5, mosaic 1, mixup 0, copy_paste .1。批量 workers 4，device 0。不要额外调参。
- 不修改 `Ultralytics/` 模型或训练代码。Faster R-CNN 使用 torchvision 官方 COCO_V1 ResNet50-FPN 权重和仓库 adapter；保留其原生分类/RPN/ROI 损失及 COCO 预处理。报告应说明它与 YOLO 的架构差异。
- 缺少权重时只下载官方预训练文件。禁止从 YAML 随机初始化后继续，禁止以其他权重代替。下载/检查失败时停止对应批次并报告。
- 训练只读原始图像与标签；结果写到 runs 中。串行运行并保存完整日志，不删除或覆盖已有实验结果。

## 执行步骤

1. 查看 `yolo_master_deer/README.md` 和 `yolo_master_deer/docs/comparison_cv_parameters.md`，检查磁盘空间、GPU、Python、torch/torchvision 是否兼容。进入仓库根目录，设置 `export DEER_SPLITS_ROOT=/data/linshe/splits_v2`。
2. 执行下面的划分命令。随后运行 validate_splits.py。检查三折固定 test 的 test.txt SHA256 完全相同、所有校验通过且每场景配额吻合。

```bash
python scripts/linshe_dataset/make_splits.py \
  --raw-root /data/linshe/day_plus \
  --out-root /data/linshe/splits_v2 \
  --scene-map 'day_indoor=白天室内,day_outdoor=白天室外,night_indoor=夜晚室内,night_outdoor=夜晚室外' \
  --unparsed-policy random \
  --test-seed 20260717 --base-seed 20260717 \
  --split-strategy video_aware_v2 --all-folds --materialize none

python scripts/linshe_dataset/validate_splits.py \
  --raw-root /data/linshe/day_plus --out-root /data/linshe/splits_v2
```

3. 安装/确认本地仓库依赖，然后逐个补齐预训练权重。若文件已存在，不要覆盖；检查完整文件大小并在 dry-run 中核验，保存每个文件的 SHA256。YOLO11n、YOLO26n 从 `scripts/download_weights.py` 的官方 ultralytics/assets URL 获取；Faster R-CNN 从脚本中的 `download.pytorch.org` 官方 URL 获取；Master 和 YOLOv8n 也必须存在。遇到网络故障可用同源的受信下载方式重试，不能换用非官方 checkpoint。

```bash
python -m pip install -e .
python yolo_master_deer/scripts/download_weights.py --models yolo11n
python yolo_master_deer/scripts/download_weights.py --models yolo26n
python yolo_master_deer/scripts/download_weights.py --models fasterrcnn
```

4. 先运行全量预检查，不带 `--run`。必须确认 45 个 dry-run 全部成功、模型权重均存在、模型 YAML 对应且 fixed-test 哈希未变化。dry-run 失败时不要启动任何训练，先给出失败项和 traceback。

```bash
python yolo_master_deer/scripts/run_comparison.py \
  --splits-root /data/linshe/splits_v2 --device 0
```

5. 预检查通过后串行开始 45 组训练。保存 stdout/stderr 到独立的新日志文件，定期报告完成数量/GPU/磁盘状态。任务意外中断时，先检查已有 run 的 results.csv 和 run_manifest.json，只从未完成任务继续；对每个缺失任务单独调用 runner，例如 `--data fold1 --seeds 123 --models yolo26n`。绝不重跑已经存在的 run，因为 `exist_ok=false` 会有意阻止覆盖。训练目录名为 `compare_<model>_foldN_seedS`。

```bash
mkdir -p yolo_master_deer/logs
python yolo_master_deer/scripts/run_comparison.py \
  --splits-root /data/linshe/splits_v2 --device 0 --run \
  > yolo_master_deer/logs/comparison_cv_$(date +%Y%m%d_%H%M%S).log 2>&1
```

6. 确认所有 45 个 run 完成后再跑固定 test 评估和结果汇总。训练期间只使用 val 选择模型，不要提前查看 test 结果来调参。

```bash
python yolo_master_deer/scripts/evaluate_test_all.py \
  --splits-root /data/linshe/splits_v2 --device 0

python yolo_master_deer/scripts/summarize_comparison.py
```

## 最终交付

报告数据审查和 split 校验结果、fixed-test SHA256、数据总数和每场景配额、种子及模型矩阵、每个权重的来源/SHA256、全部 run 是否成功及失败日志、每折每模型三个训练种子的 val/test P/R/mAP50/mAP50-95 均值和标准差、资源和软件版本。指出三个 fold 共享 test、三个 seed 的测试结果不构成独立 test 样本。汇总输出应位于 `yolo_master_deer/runs/comparison_summary/`；保留全部训练 checkpoint、日志和 manifest。
