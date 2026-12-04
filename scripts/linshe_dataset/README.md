# 林麝数据审查与独立三折划分

脚本兼容 Python 3.8+，依赖 `pillow pyyaml filelock`。数据审查、划分和校验分别由
`audit_dataset.py`、`make_splits.py`、`validate_splits.py` 完成。

## 划分定义

策略为 `video_aware_v3/1.0.0`。三个 fold 是三次独立、可复现的分层帧级随机留出；每个 fold
都有自己的 train/val/test，test 可以跨 fold 重叠或不同，不固定共享，也不是传统互斥 k-fold。
每个场景分别计算 `test=round(n*0.2)`、`val=round(n*0.1)`、`train=n-test-val`。

按文件名正则 `^(.+)_frame_(\\d+)\\.(jpg|jpeg|png|bmp)$` 识别视频。每个场景内以
video_id 为分层分配单位、再在视频内部随机抽帧；不会把整个视频分到单一集合。尽量让视频
同时覆盖 train/val/test 是软约束，配额和互斥性优先，无法覆盖的原因会写入视频分配报告。
未解析文件默认排除；此前已明确要求的 95 张文件可通过 `--unparsed-policy random` 纳入场景级
随机池，清单以 `__unparsed__:` 标识，不伪造 video_id，也不计入真实视频覆盖率。

## Linux 运行

在代码仓库根目录运行，按数据中的实际目录映射四个场景。输出请使用新目录，不要覆盖旧版
`splits_v2`：

```bash
python -m pip install pillow pyyaml filelock

python scripts/linshe_dataset/audit_dataset.py \
  --raw-root /data/linshe/day_plus \
  --out-root /data/linshe/splits_v3_independent \
  --scene-map 'day_indoor=白天室内,day_outdoor=白天室外,night_indoor=夜晚室内,night_outdoor=夜晚室外' \
  --unparsed-policy random --base-seed 20260717 --seed-stride 1

python scripts/linshe_dataset/make_splits.py \
  --raw-root /data/linshe/day_plus \
  --out-root /data/linshe/splits_v3_independent \
  --scene-map 'day_indoor=白天室内,day_outdoor=白天室外,night_indoor=夜晚室内,night_outdoor=夜晚室外' \
  --unparsed-policy random --base-seed 20260717 --seed-stride 1 \
  --split-strategy video_aware_v3 --all-folds --materialize none

python scripts/linshe_dataset/validate_splits.py \
  --raw-root /data/linshe/day_plus \
  --out-root /data/linshe/splits_v3_independent \
  --unparsed-policy random --base-seed 20260717 --seed-stride 1
```

fold seed 按 `base_seed + fold_id * seed_stride` 计算。可以用 `--fold 0`、`--fold 1` 或
`--fold 2` 单独生成；使用 `--all-folds` 一次生成三套。`--materialize none` 只写绝对路径清单，
不复制图片；若 Ultralytics 不能从原路径推导标签路径，可使用 `--materialize symlink`，在
输出目录生成 fold 专属图片和标签软链接。

## 输出

每个 fold 生成 `train.txt`、`val.txt`、`test.txt`、`data_foldN.yaml`、CSV/JSONL manifest、
`split_summary_foldN.json`、`test_hash_foldN.txt`、`video_coverage_foldN.csv`、
`video_allocation_foldN.csv` 和 `split_strategy_foldN.json`。根目录生成 `audit_report.md/json`、
`validate_report.md/json`。校验报告包含各场景配额、整体比例、各 fold test 哈希、两两
train/val/test overlap/Jaccard、视频覆盖率和训练命令示例。

策略锁记录版本、数据指纹、fold seed 和全部产物哈希。重复执行仅接受完全一致的产物；发现旧版、
参数不一致、被篡改或不完整的 fold 时会报错。需重建时，明确指定一个新的输出目录。所有写入
都位于输出目录，原始数据仅扫描读取。

## 训练示例

```bash
yolo detect train model=yolo11n.pt data=/data/linshe/splits_v3_independent/fold0/data_fold0.yaml epochs=100 imgsz=640 seed=20260717 deterministic=True project=runs/linshe name=fold0
yolo detect train model=yolo11n.pt data=/data/linshe/splits_v3_independent/fold1/data_fold1.yaml epochs=100 imgsz=640 seed=20260718 deterministic=True project=runs/linshe name=fold1
yolo detect train model=yolo11n.pt data=/data/linshe/splits_v3_independent/fold2/data_fold2.yaml epochs=100 imgsz=640 seed=20260719 deterministic=True project=runs/linshe name=fold2
```

三个 fold 的 test 并不相同。测试指标应按 fold 分开报告；三次划分共享部分视频帧，评估的是已出现视频内的帧级泛化，不代表对未见视频的泛化能力。
