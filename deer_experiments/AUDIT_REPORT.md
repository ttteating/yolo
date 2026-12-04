# YOLO-Master 论文复现审计报告

审计对象：`deer_experiments/` 中的训练配置、模型图和训练/验证入口；对照论文 *YOLO-Master: MOE-Accelerated with Specialized Transformers for Enhanced Real-time Detection*（arXiv:2512.23273v2）、本地中文精读、以及仓库官方 ES-MoE 实现。

## 1. 一句话结论

这份代码属于**部分复现 + 林麝领域迁移**：主实验实际是 YOLOv8n 上的 ES-MoE 迁移模型，另有加载 YOLOv12n 和作者 YOLO-Master-EsMoE-N 完整权重的迁移对照，但损失、稀疏推理和主实验基座均未忠实复现论文最终配置。

## 2. 逐项核对表

证据中的路径均相对于仓库根目录 `D:\program\yolo-master`。论文侧证据按论文章节/表格标注；论文 PDF 没有源码式行号。

| 编号 | 论文要求 | 代码实际 | 判定 | 证据（文件:行号） | 偏差/修复建议 |
|---|---|---|---|---|---|
| A1 | YOLOv12-Nano 基座；论文最终模型沿用 YOLOv12 风格主干 | 主 `moe` arm 明确使用 YOLOv8n：主干块是 `C2f`、尾部 `SPPF`；不是 YOLOv12 的 `C3k2`/`A2C2f` 主干。独立 `paper_master` arm 才加载官方 YOLO-Master 模型完整权重 | ❌ 不一致（必须改） | `deer_experiments/configs/models/yolov8n-moe.yaml:1-3,15,30`；`deer_experiments/scripts/experiment_runtime.py:37-47,56-58`；论文 §3、官方 `ultralytics/cfg/models/master/v0/det/yolo-master-n.yaml:12-24` | 若目标是复现论文模型，应将主 arm 改为官方 YOLOv12/YOLO-Master 架构或直接使用其对应 checkpoint；保留 YOLOv8n 可作为单独迁移消融，不能称作论文模型复现。 |
| A2 | ES-MoE 仅放 Backbone，共 4 个阶段，Neck 不插 | 主图在 P2、P3、P4、P5（SPPF 前）插 4 个 ES_MOE，全部在 Backbone；位置数量/尺度吻合。但所在基础块仍是 YOLOv8 C2f，不等同官方图中的 C3k2/A2C2f | ❌ 不一致（必须改） | `deer_experiments/configs/models/yolov8n-moe.yaml:12-30`；官方 `ultralytics/cfg/models/master/v0/det/yolo-master-n.yaml:10-24` | 插入位置思路正确；要复现整体架构，需连同主干块和相应层连接一起替换为官方图。 |
| A3 | 标准三尺度检测输出 P3/P4/P5；论文配置不是端到端头 | 主图用普通 `Detect`，`end2end: false`，输出索引对应三尺度；P3/P4/P5 结构存在。其检测头是 YOLOv8 标准头，非 YOLOv12 主干对应的原论文模型 | ⚠️ 合理偏离（领域迁移可接受） | `deer_experiments/configs/models/yolov8n-moe.yaml:9-10,32-45`；官方 `ultralytics/cfg/models/master/v0/det/yolo-master-n.yaml:26-44` | 三尺度 Detect 本身正确；如声称论文架构复现，仍需采用官方整图。 |
| A4 | 输入 640×640 RGB；COCO 80 类 | `imgsz: 640`；模型与数据集均为 1 类 `deer` | ⚠️ 合理偏离（领域迁移可接受） | `deer_experiments/configs/train/experiment.yaml:7-9`；`deer_experiments/configs/models/yolov8n-moe.yaml:5`；`deer_experiments/configs/datasets/deer_day.yaml:5-6` | 640 保持一致。林麝单类迁移应使用 `nc=1`，不需要改回 COCO 80 类。 |
| B1 | 专家数 E=4 | 模型每个 ES_MOE 显式传入 4 个专家 | ✅ 一致 | `deer_experiments/configs/models/yolov8n-moe.yaml:17,21,25,29`；解析器将其作为 `num_experts` 传给 ES_MOE：`ultralytics/nn/mixture_registry.py:141-156` | 无需改。 |
| B2 | Top-K K=2 | 四个模块均传入 `top_k=2` | ✅ 一致 | `deer_experiments/configs/models/yolov8n-moe.yaml:17,21,25,29`；`ultralytics/nn/modules/moe/modules.py:417-420` | 无需改。 |
| B3 | 专家为深度可分离卷积，异构奇数卷积核 | `EfficientExpertGroup` 包装 depthwise-separable conv；4 专家默认核为 3/5/7/9。论文精读列举 3/5/7 并以省略号表示异构奇数核 | ✅ 一致 | `ultralytics/nn/modules/moe/modules.py:488-493`；`ultralytics/nn/modules/moe/experts.py:299-303`；论文 §5.1 | 四专家对应 3/5/7/9，属于延续异构核设计。 |
| B4 | GAP → 1×1 → SiLU → 1×1，通道缩减 γ=8 | `DynamicRoutingLayer` 实现该顺序；hidden=`max(C//8,8)`；YAML reduction=8 | ✅ 一致 | `ultralytics/nn/modules/moe/routers.py:443-458`；`deer_experiments/configs/models/yolov8n-moe.yaml:17,21,25,29` | 无需改。 |
| B5 | 训练 Soft Top-K；推理 Hard Top-K 且只算所选专家 | 训练路由权重是可导 Soft Top-K，但训练前向仍计算所有专家；eval 路由给 Hard Top-K 权重，但主图将稀疏执行关闭，实际仍走 dense expert 计算 | ❌ 不一致（必须改） | `ultralytics/nn/modules/moe/routers.py:484-492`；`ultralytics/nn/modules/moe/modules.py:557-569,617-623`；`deer_experiments/configs/models/yolov8n-moe.yaml:17` | 训练 dense 计算与当前仓库实现一致，但没有论文声称的稀疏加速。要复现硬件稀疏执行，需启用 sparse inference 并实测推理路径。 |
| B6 | `use_sparse_inference=True` | 主模型 YAML 第 6 个 ES_MOE 参数显式为 `false`；`experiment_runtime` 记录 `use_sparse_inference: False`。论文模型验证回调也会把它关掉 | ❌ 不一致（必须改） | `deer_experiments/configs/models/yolov8n-moe.yaml:17,21,25,29`；`deer_experiments/scripts/experiment_runtime.py:109-113`；`deer_experiments/scripts/paper_runtime.py:94-104` | 主实验要追求论文稀疏推理应将参数设为 true；论文验证脚本目前为评估稳定性主动关闭，报告结果不能用来证明稀疏加速。 |
| C1 | 总损失包含检测项和负载均衡项 L_LB | `moe` arm 把 `moe_aux_gain` 设为 0，因此没有有效辅助负载损失；只有 `moe_aux` arm 加辅助损失 | ❌ 不一致（必须改） | `deer_experiments/scripts/train.py:109-112`；`deer_experiments/configs/train/experiment.yaml:2,5`；官方收集辅助项 `ultralytics/nn/mixture_loss.py:15-29,488-501` | 若该 arm 被称为论文 YOLO-Master，应给它启用负载均衡损失；无损失 arm 可保留为对照消融。 |
| C2 | 最终检测项为分类 BCE + 定位 CIoU，另加负载项 | 实际有效 YOLO 增益为 `box=7.5`、`cls=0.5`、`dfl=1.5`；配置未显式覆盖 BCE/CIoU 类型，沿用框架检测 criterion | ❌ 不一致（必须改） | `deer_experiments/configs/train/experiment.yaml:24-26`；默认值 `ultralytics/cfg/default.yaml:174-177` | 最终 Config 5 要求去掉 DFL；分类/定位的框架增益应与论文最终实现口径核对，不能把仍启用 DFL 的配置称作 Config 5。 |
| C3 | 论文最终 Config 5 关闭 DFL | `dfl: 1.5` 明确启用，且训练入口未置零 | ❌ 不一致（必须改） | `deer_experiments/configs/train/experiment.yaml:26`；默认值 `ultralytics/cfg/default.yaml:177`；论文 Table 8 Config 5 | 若复现 Config 5，设 `dfl: 0.0`，并确认 criterion 的 DFL 分支按零权重跳过；林麝微调若保留 DFL，应标记为迁移变体。 |
| C4 | 论文负载项为 MSE 形式，最终 λ_LB=1.5 | 仓库 ES_MOE 使用 GShard `E * sum(usage²)`；默认 `balance_loss_coeff=1.0`，训练 arm 的额外 gain 默认 `aux_gain=1.0`。GShard 与论文 MSE 在均匀分配处同为最优且在 simplex 上梯度方向相同，但数值和梯度尺度不相同，不能说是等式 | ❌ 不一致（必须改） | `ultralytics/nn/modules/moe/modules.py:712-719`；`ultralytics/nn/modules/moe/loss.py:16-26`；`ultralytics/nn/modules/moe/modules.py:508-509`；`deer_experiments/configs/train/experiment.yaml:5`；论文 §4.3/Table 8 | 精确复现需实现论文 MSE 并使用 λ=1.5，或明确将官方 GShard 作为替代目标并校准系数、报告公式。当前 1.0 不是论文的 1.5。 |
| C5 | 负载均衡是论文 MoE 核心目标；比较可做关/开消融 | `moe` 与 `moe_aux` 的主要区别确实是辅助负载损失 gain=0/1；这是可解释的消融设计，但论文最终模型本身使用负载损失，不是默认关闭的 `moe` arm | ❌ 不一致（必须改） | `deer_experiments/configs/train/experiment.yaml:2,5`；`deer_experiments/scripts/train.py:109-112`；论文 Table 8 Config 5 | 把 `moe_aux`（并修正 loss/权重）作为论文机制 arm；`moe` 只标注为“无辅助损失消融”。 |
| D1 | 论文 COCO 配方：600 epochs、总 batch 256、SGD、cosine；迁移训练可适当改配方 | 主实验 100 epochs、batch 16、AdamW、lr0=0.001；`cos_lr` 未设置，框架默认 false，即非 cosine。迁移小数据下这些更改可接受 | ⚠️ 合理偏离（领域迁移可接受） | `deer_experiments/configs/train/experiment.yaml:7-22`；`ultralytics/cfg/default.yaml:33`；论文 §4.1 | 这些参数无需为林麝迁移强行改成 COCO 配方；论文对照要另行记录与论文差异。 |
| D2 | Mosaic=1.0、Copy-Paste=0.1、Nano 关闭 MixUp | Mosaic 默认 1.0；MixUp 默认 0.0；Copy-Paste 默认 0.0，且训练配置没有覆盖；默认 close_mosaic=10，最后 10 轮关闭 Mosaic | ⚠️ 合理偏离（领域迁移可接受） | `ultralytics/cfg/default.yaml:34,194-198`；`deer_experiments/configs/train/experiment.yaml:1-38`；论文 §4.1 | MixUp 与 Mosaic 初始概率符合；缺少 Copy-Paste 和末段关闭 Mosaic 与论文配方不同。小规模单类数据可避免激进合成增强，但应在实验记录中明确。 |
| D3 | 论文基座是 YOLOv12-N；YOLO-Master 使用对应作者 MoE checkpoint | 自研主 arm 要求本地 `weights/yolov8n.pt` 并将其映射到 YOLOv8n+MoE；独立 `run_paper_validation.py` 使用 `yolo12n.pt` 与 `YOLO-Master-EsMoE-N.pt` 完整权重。三者均不在当前 weights 目录 | ⚠️ 合理偏离（领域迁移可接受） | `deer_experiments/configs/train/experiment.yaml:4`；`deer_experiments/scripts/experiment_runtime.py:37-47,61-89`；`deer_experiments/scripts/run_paper_validation.py:27-29`；`deer_experiments/weights/README.md:5-10` | YOLOv8n 可作迁移对照；要跑论文模型对照，需准备后两种权重。文件缺失导致目前无法执行任一训练。 |
| E1 | 训练脚本应导入当前仓库官方代码 | `ROOT` 指向 `deer_experiments`，`FRAMEWORK=ROOT/YOLO-Master`；该子目录不存在，官方 `ultralytics/` 实际位于仓库根目录 | ❌ 不一致（必须改） | `deer_experiments/scripts/train.py:16-19,189-195`；`deer_experiments/scripts/experiment_runtime.py:15-17`；`deer_experiments/scripts/paper_runtime.py:13-16` | 将 framework 根改为 `ROOT.parent`，并同步 `BASE_CONFIG`、`CONFIGS` 到仓库根目录下的真实 YAML 路径。weights 齐备后当前入口将在 `train.py:190` 抛出 `Local YOLO-Master checkout not found`。 |
| E2 | 数据相对路径应能解析到 `C:\Users\Eattin\Downloads\data.rar\data` | YAML 无 `path`，相对路径按 YAML 所在目录解析；day 实际到 `deer_experiments/data/day_data/day_data/images/...`，night 到 `deer_experiments/data/night_data/images/...`，都不会自动指向 Downloads | ❌ 不一致（必须改） | `deer_experiments/configs/datasets/deer_day.yaml:1-3`；`deer_experiments/configs/datasets/deer_night.yaml:1-3`；`deer_experiments/configs/datasets/deer_mixed.yaml:1-7`；解析检查 `deer_experiments/scripts/train.py:91-100` | 建议在 `D:\program\yolo-master\deer_experiments\data` 建 junction，目标为 `C:\Users\Eattin\Downloads\data.rar\data`。PowerShell：`New-Item -ItemType Junction -Path .\data -Target 'C:\Users\Eattin\Downloads\data.rar\data'`。这与现有 `../../data/...` 相对路径兼容。 |
| E3 | 训练前应存在所选 checkpoint | `deer_experiments/weights/` 目前只有 README；`yolov8n.pt`、`yolo12n.pt`、`YOLO-Master-EsMoE-N.pt` 均缺失 | ❌ 不一致（必须改） | 目录现状 `deer_experiments/weights/README.md:1-10`；主训练失败行 `deer_experiments/scripts/train.py:187-188`；论文验证失败行 `deer_experiments/scripts/run_paper_validation.py:125-126` | 按实验 arm 下载/放入对应权重。主 YOLOv8n 实验缺权重会先在 train.py 第 188 行失败；论文验证 arm 会在 run_paper_validation.py 第 126 行失败。 |

## 3. 必须修改的硬伤（Top 5）

1. **主 arm 基座与论文不同。** `deer_experiments/configs/models/yolov8n-moe.yaml:1-3,15,30` 是 YOLOv8n/C2f/SPPF；论文模型为 YOLOv12-Nano 体系。若要叫论文复现，主模型图要替换成官方架构；当前 YOLOv8n 应保留为迁移消融。
2. **最终损失配置不符。** `deer_experiments/configs/train/experiment.yaml:26` 的 DFL=1.5，而论文 Table 8 Config 5 关闭 DFL；`moe` arm 还在 `deer_experiments/scripts/train.py:109-112` 将负载损失关掉。实现论文 arm 应 DFL=0，并始终启用负载损失。
3. **负载项公式与系数不符。** 官方 ES_MOE 在 `ultralytics/nn/modules/moe/modules.py:712-719` 用 GShard 形式，默认系数为 1；论文最终配置写的是 1.5×MSE。需要实现论文公式/系数，或把它明确声明为另一种目标并重新校准。
4. **推理没有论文稀疏执行。** `deer_experiments/configs/models/yolov8n-moe.yaml:17,21,25,29` 传入 `false`，而模块只在 sparse 开启时跳过未选专家（`ultralytics/nn/modules/moe/modules.py:557-569,617-623`）。设为 true 并验证实际执行专家数、延迟和精度。
5. **本机路径和依赖文件无法通过入口检查。** `deer_experiments/scripts/train.py:17,187-190` 指向不存在的 `deer_experiments/YOLO-Master`，权重也缺失；数据路径当前落在不存在的 `deer_experiments/data`。修正框架根路径、建立数据 junction、放置对应 checkpoint 后才能进入模型构建。

## 4. 林麝迁移场景下的合理设计（无需为 COCO 口径改回）

- `nc=1` 和类别名 `deer` 是正确的任务迁移设置，不应保留 COCO 的 80 类输出。
- 640 输入分辨率保留了论文 Nano 档尺寸。
- 100 epochs、batch 16、AdamW/lr0=0.001 相比 COCO 从零训练的 600 epochs/batch 256/SGD，属于小数据微调可接受的配方变化；论文对照结果需注明该训练配方不同。
- 关闭 MixUp 与论文 Nano 配方一致。省略 Copy-Paste、在最后 10 轮关闭 Mosaic 对小规模单类数据也可作为迁移选择，但不是论文增强配方的逐项复刻。
- 使用 `yolov8n.pt` 初始化自研 YOLOv8n arm，可作为迁移实验；不能把其架构结果与作者 YOLO-Master checkpoint arm 混称为论文原模型。

## 5. 跑通前的最终检查清单

1. 安装并验证本仓库环境：在仓库根目录执行 `pip install -e .`，再确认 `python -c "import ultralytics; print(ultralytics.__file__)"` 指向 `D:\program\yolo-master\ultralytics`。
2. 修改 `train.py`、`experiment_runtime.py`、`paper_runtime.py` 的 framework/config 路径，使其指向仓库根目录，不再拼接不存在的 `YOLO-Master` 子目录。
3. 建立数据目录 junction：`New-Item -ItemType Junction -Path .\deer_experiments\data -Target 'C:\Users\Eattin\Downloads\data.rar\data'`；确认 day/night 的 train、val 图片目录都存在。
4. 按计划的 arm 准备权重：自研 YOLOv8n arm 放 `deer_experiments/weights/yolov8n.pt`；论文模型对照另放 `yolo12n.pt` 和 `YOLO-Master-EsMoE-N.pt`。
5. 先分别执行 `python scripts/train.py --dry-run`、`python scripts/train.py --check-model`，再做 1 epoch smoke run；论文模型对照用 `python scripts/run_paper_validation.py --check-model` 检查两个 checkpoint。Dry-run 只验证数据/参数，不验证模型架构或稀疏推理。
