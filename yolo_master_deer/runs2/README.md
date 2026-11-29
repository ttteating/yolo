# 已批准改进实验产物

使用解释器 `C:/Users/Eattin/AppData/Local/Programs/Python/Python312/python.exe`，从仓库根目录执行。

- `data/`：原数据的独立内容校验副本，框架缓存仅生成于副本。
- `manifests/data.json`：3800张划分内图片及标签的来源、SHA256、split、分层信息。
- `diagnostics/baseline_test/`：18组原生test预测及AP，所有AP与原正式基线一致。
- `diagnostics/baseline_val/`：day两模型三seeds原生val预测。
- `diagnostics/baseline_dup.csv`：完整18组DUP表；逐图多余框数见`baseline_metrics/`。
- `diagnostics/baseline_gap.json`：固定57张val_test_like子集与原test并列结果。
- `diagnostics/a1_val_grid.json`：只用val的3×3网格、双目标误杀分子与分母。
- `diagnostics/a1_selection.json`：冻结参数和输入预测哈希。
- `diagnostics/a1_test/`：冻结参数后的一次正式test验收。
- `stage0_a1_report.md`：阶段报告。
- `../docs/eval_sets/neg_basin_review.json`：全部68张空标签候选的视觉复核记录。

## 命令

以下是执行记录；预测流和test验收拒绝覆盖，不要重复执行已完成步骤。

```powershell
$py = 'C:/Users/Eattin/AppData/Local/Programs/Python/Python312/python.exe'
& $py yolo_master_deer/scripts/improvement_data.py --run
& $py yolo_master_deer/scripts/evaluate_test_all.py --output-dir yolo_master_deer/runs2/diagnostics/baseline_test --data-dir yolo_master_deer/runs2/configs --export-predictions
& $py yolo_master_deer/scripts/evaluate_test_all.py --scene day --split val --output-dir yolo_master_deer/runs2/diagnostics/baseline_val --data-dir yolo_master_deer/runs2/configs --export-predictions
& $py yolo_master_deer/scripts/diagnose_improvements.py --phase baseline --run
& $py yolo_master_deer/scripts/diagnose_improvements.py --phase a1 --run
& $py yolo_master_deer/scripts/diagnose_improvements.py --phase a1-test --run
& $py yolo_master_deer/scripts/diagnose_improvements.py --phase report --run
```

## 当前训练阻塞

day/val的2张和day/test的8张空标签图片均未见盆，正式含盆无鹿评估清单为空，FP-bg记N/A。
训练集只有2张现有含盆且未见鹿的候选，已经包含在原训练集；另1张右侧可见鹿局部，排除。
不能把它们复制成70张“新增负样本”，也不能将训练图片用于独立评估。
依照已批准计划第6节，C/B训练未启动，需补充来自训练来源的新负样本（70–113张）和独立评估来源。

## 输出路径修正记录

缓存评分器最初实例化原生验证器时，框架自动创建了92个默认空目录。
发现后已显式指定`runs2/diagnostics/cache_scoring`作为评分器save_dir，并将这92个确认空且属于本次评分的目录
移至`diagnostics/empty_default_directories/`；路径与时间记录见相邻manifest。未修改既有实验runs内容。
