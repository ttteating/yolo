# 林麝 SA VPE 视觉提示过滤器：三基线评估

## 实验口径

- 以下指标均为本次运行新评估结果；没有引用旧训练日志或历史 val 指标。
- 验证/测试推理参数：imgsz=960, NMS IoU=0.7, max_det=300, `amp=True` 参数传入。
- mAP 使用 Ultralytics 检测验证默认 conf=0.001；部署 P/R 在 conf=0.25、IoU=0.50 下按逐图一对一匹配计算。
- margin 仅在 val 上从 0.00、0.05、0.10、0.15 搜索；测试集只推理一次并应用已选 margin。
- 阈值选择：约束 whole 类 AP50 与 AP50-95 均不低于新跑 val baseline，最大化重复部位检出率；平局依次优先 mAP50-95、mAP50 和更大 margin。
- SAVPE 六类按固定顺序 whole、part_head、part_ear、part_leg、part_half、other_part；检测器 checkpoint 本身仍是单类动物检测，SAVPE 语义类别不覆盖检测器类别 ID。
- 整体 mAP 与 conf=0.25 的 P/R 按原单类检测器输出计算；whole 类 AP 单独仅统计 SAVPE 判为 whole 的预测框，并与整动物 GT 匹配。
- 空间门控：候选语义部位与任一语义 whole 框 IoU>=0.7 或中心严格位于 whole 框内部时可抑制；门控外检测保留。
- 重复率分母按指定的更严格交集统计：语义部位框必须同时 IoU>=0.7 且中心严格位于对应 whole 框内部。边界相等不算“内部”。
- 重复率分子是实际被抑制的部位检测框；由于抑制门控是 OR、分母是 AND，该比率按要求可超过 100%。
- 提示嵌入校验：[6, 512]，类别计数 [8, 8, 3, 5, 3, 6]，共 33 个提示样本。
- 既有 visual_prompts.pt 是按第 0 步产物读取，本次没有修改嵌入或任何检测权重。

## 九组组合结果

| 基线 | split | margin | val mAP50 Δ | val mAP50-95 Δ | val P Δ | val R Δ | val whole AP50 Δ | val whole AP50-95 Δ | val 过滤框/门控命中 | val 重复率 | test mAP50 Δ | test mAP50-95 Δ | test P Δ | test R Δ | test whole AP50 Δ | test whole AP50-95 Δ | test 过滤框/门控命中 | test 重复率 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train88 | seed_123 | 0.15 | -0.0015 | -0.0020 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | 13/191 | N/A | -0.0010 | -0.0002 | +0.0033 | -0.0026 | +0.0000 | +0.0000 | 55/419 | 1375.0% (13.7500x) |
| train88 | seed_42 | 0.10 | -0.0002 | -0.0016 | +0.0021 | -0.0024 | +0.0000 | +0.0000 | 39/218 | N/A | -0.0011 | -0.0012 | +0.0021 | -0.0037 | +0.0000 | +0.0000 | 73/441 | 1825.0% (18.2500x) |
| train88 | seed_88 | 0.15 | -0.0007 | -0.0031 | -0.0004 | -0.0078 | +0.0000 | +0.0000 | 22/221 | N/A | +0.0001 | -0.0001 | +0.0012 | +0.0000 | +0.0000 | +0.0000 | 33/394 | 825.0% (8.2500x) |
| train2027 | seed_123 | 0.15 | -0.0024 | -0.0028 | -0.0002 | -0.0025 | +0.0000 | +0.0000 | 18/188 | N/A | -0.0017 | -0.0006 | +0.0022 | -0.0026 | +0.0000 | +0.0000 | 43/407 | 1433.3% (14.3333x) |
| train2027 | seed_42 | 0.00 | -0.0306 | -0.0322 | +0.0098 | -0.0487 | +0.0000 | +0.0000 | 214/214 | 21400.0% (214.0000x) | -0.0256 | -0.0256 | +0.0057 | -0.0496 | +0.0000 | +0.0000 | 397/397 | 5671.4% (56.7143x) |
| train2027 | seed_88 | 0.10 | -0.0018 | -0.0029 | -0.0002 | -0.0052 | +0.0000 | +0.0000 | 53/206 | N/A | -0.0016 | -0.0029 | +0.0033 | -0.0050 | +0.0000 | +0.0000 | 62/394 | 1550.0% (15.5000x) |
| train2026 | seed_123 | 0.00 | -0.0307 | -0.0224 | +0.0067 | -0.0426 | +0.0000 | +0.0000 | 179/179 | 17900.0% (179.0000x) | -0.0288 | -0.0271 | +0.0220 | -0.0448 | +0.0000 | +0.0000 | 391/391 | 13033.3% (130.3333x) |
| train2026 | seed_42 | 0.15 | -0.0058 | -0.0054 | -0.0004 | -0.0073 | +0.0000 | +0.0000 | 25/210 | N/A | -0.0011 | -0.0006 | +0.0022 | -0.0012 | +0.0000 | +0.0000 | 34/430 | 485.7% (4.8571x) |
| train2026 | seed_88 | 0.00 | -0.0150 | -0.0155 | +0.0037 | -0.0207 | +0.0000 | +0.0000 | 178/178 | 17800.0% (178.0000x) | -0.0376 | -0.0302 | +0.0143 | -0.0484 | +0.0000 | +0.0000 | 403/403 | 13433.3% (134.3333x) |

表中 Δ 均为过滤后减去同一次新跑的未过滤基线；重复率列为过滤后值，未过滤基线为 0。

## 实际输入路径

- YOLOE SAVPE 权重：`/root/autodl-tmp/YOLOE-Real-Time-Seeing-Anything-main/pretrain/yoloe-v8s-seg.pt`
- 类别嵌入：`/root/autodl-tmp/yolo-master/visual_prompts.pt`
- 数据源：`/root/autodl-tmp/linshe/splits_three_seeds`
- 输出目录：`/root/autodl-tmp/yolo-master/linshe_visual_prompt/experiments/linshe_sa_vpe_20261124_2310`
- 基线 train88：`/root/autodl-tmp/yolo-master/yolo_master_deer/runs/compare_yolov8n_split123_train88/weights/best.pt`
- 基线 train2027：`/root/autodl-tmp/yolo-master/yolo_master_deer/runs/compare_yolov8n_split123_train2027/weights/best.pt`
- 基线 train2026：`/root/autodl-tmp/yolo-master/yolo_master_deer/runs/compare_yolov8n_split123_train2026/weights/best.pt`
- seed_123 YAML：`/root/autodl-tmp/yolo-master/linshe_visual_prompt/experiments/linshe_sa_vpe_20261124_2310/data_configs/seed_123.yaml`；val：`/root/autodl-tmp/linshe/splits_three_seeds/seed_123/val_images.txt`；test：`/root/autodl-tmp/linshe/splits_three_seeds/seed_123/test_images.txt`
- seed_42 YAML：`/root/autodl-tmp/yolo-master/linshe_visual_prompt/experiments/linshe_sa_vpe_20261124_2310/data_configs/seed_42.yaml`；val：`/root/autodl-tmp/linshe/splits_three_seeds/seed_42/val_images.txt`；test：`/root/autodl-tmp/linshe/splits_three_seeds/seed_42/test_images.txt`
- seed_88 YAML：`/root/autodl-tmp/yolo-master/linshe_visual_prompt/experiments/linshe_sa_vpe_20261124_2310/data_configs/seed_88.yaml`；val：`/root/autodl-tmp/linshe/splits_three_seeds/seed_88/val_images.txt`；test：`/root/autodl-tmp/linshe/splits_three_seeds/seed_88/test_images.txt`

## 运行资产与复核

- 完整路径、模型 SHA256、数据 YAML 映射及验证参数见 [`paths_and_weights.json`](./paths_and_weights.json)。
- 每组合的未过滤 val/test 检测及 GT 导出、各 val margin 的过滤 JSONL、最终 test 过滤 JSONL 与指标 JSON 在 `combinations/`。
- 全部候选 margin 汇总见 [`val_threshold_search.csv`](./val_threshold_search.csv)；最终 test 摘要见 [`test_final_results.json`](./test_final_results.json)。
- SAVPE 实际 crop 和空间独立框保留检查见 [`preflight_smoke.json`](./preflight_smoke.json) 与 [`preflight_val_predictions.json`](./preflight_val_predictions.json)。
- test 最终组合数：9/9；每组 test inference 次数为 1。
