# 第0步与A1阶段报告

全部新数据、预测和报告位于runs2；原始数据和runs未写入。

## 完整18组DUP基线

| run | mAP50-95 | 重复图/总图 | DUP | 重复框对 | 多余框数 |
|---|---:|---:|---:|---:|---:|
| compare_master_day_seed0 | 0.146557 | 4/253 | 1.5810% | 4 | 4 |
| compare_master_day_seed123 | 0.366277 | 1/253 | 0.3953% | 1 | 1 |
| compare_master_day_seed88 | 0.325867 | 3/253 | 1.1858% | 3 | 3 |
| compare_master_mixed_seed0 | 0.503946 | 12/494 | 2.4291% | 13 | 13 |
| compare_master_mixed_seed123 | 0.601105 | 14/494 | 2.8340% | 14 | 14 |
| compare_master_mixed_seed88 | 0.588080 | 18/494 | 3.6437% | 20 | 18 |
| compare_master_night_seed0 | 0.561591 | 7/241 | 2.9046% | 7 | 7 |
| compare_master_night_seed123 | 0.596370 | 10/241 | 4.1494% | 10 | 10 |
| compare_master_night_seed88 | 0.562796 | 11/241 | 4.5643% | 13 | 12 |
| compare_yolov8n_day_seed0 | 0.353990 | 5/253 | 1.9763% | 5 | 5 |
| compare_yolov8n_day_seed123 | 0.353712 | 4/253 | 1.5810% | 4 | 4 |
| compare_yolov8n_day_seed88 | 0.287693 | 6/253 | 2.3715% | 6 | 6 |
| compare_yolov8n_mixed_seed0 | 0.594996 | 21/494 | 4.2510% | 21 | 21 |
| compare_yolov8n_mixed_seed123 | 0.592358 | 16/494 | 3.2389% | 18 | 17 |
| compare_yolov8n_mixed_seed88 | 0.604121 | 40/494 | 8.0972% | 42 | 42 |
| compare_yolov8n_night_seed0 | 0.631657 | 13/241 | 5.3942% | 13 | 13 |
| compare_yolov8n_night_seed123 | 0.656574 | 7/241 | 2.9046% | 9 | 8 |
| compare_yolov8n_night_seed88 | 0.662360 | 11/241 | 4.5643% | 11 | 11 |

## 同构成验证

联合分层匹配子集仅57图，固定seed=20261107；
test存在而val缺失的multiple_w0层在子集中为0，仍有残余分布差异，不能宣称完全同构成。
AP从完整val的原生预测缓存重算，保留完整val的推理批形状，未将test AP用于选参。

| run | 原val AP | 子集AP | 原test AP |
|---|---:|---:|---:|
| compare_master_day_seed0 | 0.580782 | 0.472148 | 0.146557 |
| compare_master_day_seed123 | 0.659580 | 0.588539 | 0.366277 |
| compare_master_day_seed88 | 0.648509 | 0.583735 | 0.325867 |
| compare_yolov8n_day_seed0 | 0.657324 | 0.598587 | 0.353990 |
| compare_yolov8n_day_seed123 | 0.621435 | 0.559981 | 0.353712 |
| compare_yolov8n_day_seed88 | 0.659572 | 0.595101 | 0.287693 |

| 模型 | 同构成val AP均值±std | 中位数 | 原test AP均值±std | 中位数 |
|---|---:|---:|---:|---:|
| master | 0.548141 ± 0.065855 | 0.583735 | 0.279567 ± 0.116948 | 0.325867 |
| yolov8n | 0.584557 ± 0.021354 | 0.595101 | 0.331799 ± 0.038196 | 0.353712 |

原val列为本轮960/8原生入口重新计算的值，未混用训练回调日志中的val指标。
Master原生加载记录的四层use_sparse_inference均为False；保持检查点状态，未强切稀疏。
因此不能将本轮口径称为已验证的稀疏推理，也不能直接用历史训练val作因果比较。

## FP-bg与训练停止条件

视觉复核day/val的2张和day/test的8张空标签图：均未见盆。
训练集58张空标签中3张可见盆，其中候选#2右侧仍可见鹿的局部，排除；#3/#4未见鹿。
两张现有含盆无鹿图已属于原训练集，不能复制充作新增独立负样本；原标签未修改。
因此含盆无鹿独立评估清单为空，FP-bg为不可测（N/A），不能以0误报代替。
新增训练来源至少需70张，同时满足最终总空标签≤12%（当前上限113张）。
按已批准计划第6节第1条，缺少FP-bg基线时停止C/B改进训练；不消耗其余训练预算。
A1作为独立后处理诊断继续，不声称三问题已全部解决。

## A1阈值决策

```json
{
  "status": "frozen_for_single_test",
  "threshold": 0.8,
  "area_ratio": 0.4,
  "val_dup_reduction": 1.0,
  "validation_prediction_hashes": {
    "compare_master_day_seed0": "2fd26cca2c01b24532e18454a40601314452d7c55e6b615ab12efa09045d1fb4",
    "compare_master_day_seed123": "6162ffc76796c069f4fb693e23866ab0f5756a25b0a7669b15206b5ab50ff6d9",
    "compare_master_day_seed88": "3d7a6692fbced497742e5aedde6db4355c3f761a1f1dd3a53e911b81ab0a4e8e",
    "compare_yolov8n_day_seed0": "4f3ed750ac44e1e40ffcfd3651efbfaf312823d65382fc1a0f404193e011fb4c",
    "compare_yolov8n_day_seed123": "9988abb360c02eb6f617ce441750ef02afdc47cdfcb16d82889a0684a4486cfa",
    "compare_yolov8n_day_seed88": "55560eac620207e986fb88d84c1a0375240c6fbb3718a72f3dff14b849edee33"
  }
}
```

仅在val筛选统一阈值，冻结后test只验收一次；开关默认关闭。

| val run | 全部双目标图 | 原本两只均检出图 | 新增误杀图 | 误杀率/全部 | 误杀率/原检出 |
|---|---:|---:|---:|---:|---:|
| compare_master_day_seed0 | 181 | 176 | 0 | 0.0000% | 0.0000% |
| compare_master_day_seed123 | 181 | 158 | 0 | 0.0000% | 0.0000% |
| compare_master_day_seed88 | 181 | 157 | 0 | 0.0000% | 0.0000% |
| compare_yolov8n_day_seed0 | 181 | 161 | 0 | 0.0000% | 0.0000% |
| compare_yolov8n_day_seed123 | 181 | 167 | 0 | 0.0000% | 0.0000% |
| compare_yolov8n_day_seed88 | 181 | 171 | 0 | 0.0000% | 0.0000% |

## 基线与A1对照（day，3 seeds）

| 模型 | AP前均值±std | AP后均值±std | AP中位数前→后 | DUP前→后 | FP-bg | 超过噪声 |
|---|---:|---:|---:|---:|---|---|
| master | 0.279567 ± 0.116948 | 0.279002 ± 0.118480 | 0.325867 → 0.326430 | 1.0540% → 0.0000% | N/A | 否 |
| yolov8n | 0.331799 ± 0.038196 | 0.326783 ± 0.039449 | 0.353712 → 0.347366 | 1.9763% → 0.0000% | N/A | 否 |

master seed0：AP 0.146557 → 0.144156；保留离群值，不剔除。


yolov8n seed0：AP 0.353990 → 0.347366；保留离群值，不剔除。


## 采纳结论

master/day：AP均值变化-0.000565；满足A1门槛，可在day显式启用。
yolov8n/day：AP均值变化-0.005016；未通过A1门槛，不采纳。
compare_yolov8n_day_seed0：AP变化-0.006624，逐seed验收未通过。
compare_yolov8n_day_seed88：AP变化-0.006394，逐seed验收未通过。

不在test上调阈值补救。默认开关继续关闭；有效性只限本轮day，night/mixed未开启A1验收，不自动扩展。
AP变化未超过种子噪声时不能称为AP提升。去重结论与AP提升分开报告。

逐seed验收及DUP降幅见a1_test_summary.json；
AP差异未超过噪声时不称AP提升。默认关闭，是否采纳按所有验收门槛判断。
