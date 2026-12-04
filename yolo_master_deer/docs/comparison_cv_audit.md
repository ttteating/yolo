# 对比实验代码审查与修改记录

## 审查发现

1. 原 common.py 的 DATASETS 指向 day/night/mixed，且只支持 images/labels split 目录，不支持最新图片清单。
2. 原 run_comparison.py 为 seeds 0/88/123 × day/night/mixed × master/yolov8n，共 18 组。
3. 原 train.py 已从真实 .pt 权重启动，pretrained=True，Master 有完整官方权重哈希校验及四个 ES_MOE 架构检查。
4. 原训练固定参数已在修改前提取到 comparison_cv_audit.json，回归测试逐项比较，保持完全一致。
5. 官方 Ultralytics/cfg/models/11/yolo11.yaml 与 26/yolo26.yaml 已存在；YOLO26 原生 end2end=True、reg_max=1，保持不变。
6. 原框架无 torchvision Faster R-CNN 训练入口，因此新增独立适配器，不修改官方框架。
7. 历史汇总脚本只识别两个模型三个日夜场景，且含本机路径；新增独立五模型汇总，保留旧工具和 Excel 作为历史记录。

## 最终行为

- fold0/1/2 × seeds42/123/88 × 五模型，全因子 45 组。
- 使用最新 video_aware_v2/2.0.1；每折 1961/281/561；保留同一个固定 test。
- 训练 seed 与划分 seed 独立；三折数据不会因为训练 seed 而重划。
- 校验固定 test 元数据、artifact 哈希、清单与 manifest 一致、四场景精确配额、split 互斥、标签存在及单类 HBB 格式。
- Master/YOLOv8n/YOLO11n/YOLO26n 共享原 train_args，官方模型实现不变。
- Faster R-CNN 的 COCO 完整模型严格加载，再替换类别预测层；不退回随机权重训练。
- 权重不存在就报错；既不自动改参数，也不自动跳过模型。
- 数据根目录可通过 --splits-root 或 DEER_SPLITS_ROOT 设置；所有新输出使用相对仓库定位。

## 核对与限制

已通过七项回归测试：参数保持、45 组矩阵、历史结果隔离、坐标/空标签/AP、
完整 COCO 形状 state_dict 加载与原生前反向、合成训练/EMA 保存、真实 YOLODataset 增强到 Faster R-CNN 坐标转换。
Master fold0 的真实数据 dry-run 已通过；数据来自此前完整独立校验通过的三折数据集。
新增三个官方预训练权重下载均受当前网络超时影响，未完成本机真实加载验证；正式训练未启动。
训练参数的数值保持不代表 Faster R-CNN 原生损失、FrozenBN、预处理和 proposal 机制与 YOLO 完全相同。

完整命令、权重来源、输出、复现说明见 ../README.md。
