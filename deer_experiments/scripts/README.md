# 训练入口

## MoE 调参：seed42、88、66，早停20轮

MoE+Aux 使用同一个入口，先固定辅助系数1.0，筛选三档学习率（共9次训练）：

```bash
python scripts/run_moe_tuning.py --experiment moe_aux --dry-run
nohup python -u scripts/run_moe_tuning.py --experiment moe_aux --device 0 --run > moe_aux_tuning.log 2>&1 &
tail -f moe_aux_tuning.log
```

结果单独保存在 `runs/moe_aux_tuning/`。先等正在运行的 MoE 批次结束再启动，避免争用同一张GPU。学习率筛选完成后，可指定选定的学习率，再用 `--aux-gains 0.1 0.5 1.0` 筛选辅助系数；每个系数仍跑三个种子。辅助系数由框架现有归一化和预算机制作用，不表示原始损失直接占比。默认系数1.0与之前 moe_aux 设置一致，不保证一定提升精度。

在服务器项目根目录执行：

```bash
python scripts/run_moe_tuning.py --dry-run
nohup python -u scripts/run_moe_tuning.py --device 0 --run > moe_tuning.log 2>&1 &
tail -f moe_tuning.log
```

默认日间数据，YOLOv8n+MoE（无辅助损失），使用 `weights/yolov8n.pt`。按学习率 0.00005、0.0001、0.0005 各跑 seed42、88、66，共9次独立训练。每次最多60轮，patience=20；`close_mosaic=0`，不在最后10轮关闭 Mosaic。AdamW beta1=0.937，其余沿用旧60轮 MoE 实验的主要优化设置；三个学习率共享同一配方。不会自动重跑 baseline 或完整预训练 YOLO-Master。

输出为 `runs/moe_tuning/day_时间戳/`，配置保存到 `configs/`，模型和逐次结果在 `training/`，多种子统计在 `summary/seed_statistics.csv`。每次从原始预训练权重开始；中途失败立即停止，重启会新建批次，不续训。可用 `--data night`、`--epochs 100` 或 `--lrs 0.0001` 覆盖，未指定时按上述设置运行。此次是对之前表现较弱的 YOLOv8n+MoE 做优化，不改变论文对照的默认设置。

## 汇总全部实验结果

在项目根目录运行（只读取结果，不加载模型或启动训练）：

```bash
python scripts/summarize_all.py
```

自动递归扫描 `runs/` 下的 YOLOv8、MoE、YOLOv12、YOLO-Master、RT-DETR 等已保存的 `summary.json`，输出到 `reports/experiments/`：

- `report.md`：分组概览；`all_runs.csv`：去除完全相同的拷贝后全部记录。
- `selected_runs.csv`：实际纳入统计的记录；`seed_statistics.csv`：精度均值和样本标准差。
- `groups.json`：各组完整训练设置；`duplicate_copies.csv`：重复拷贝去向；`issues.csv`：损坏或没有摘要的结果。

同一模型、场景、权重、数据 YAML、模型配置、训练配方和轮数才合并；模型 YAML 按解析后的内容比较，避免换行或注释变化造成误分组。关键来源缺失时单独成组。默认同组同种子按已保存路径中的时间取最新一次，不按精度选最好的一次；全部候选保留在明细，可通过 `selected` 和 `selection_note` 核查。时间不明或最新时间并列则排除。若希望任何重复种子都不进入统计，运行 `python scripts/summarize_all.py --repeats exclude`。

只汇总某个目录，例如：

```bash
python scripts/summarize_all.py --project runs/paper --output reports/paper
```

明细另列曲线最佳轮、最后一轮 mAP50-95 及两者差值，便于定位后期退化。跑满预算的记录，以及有摘要、启用早停且末轮距最佳轮达到 patience 的记录进入统计，后者标为 `early_stop_inferred`（依据保存信息推断）；有曲线时必须与摘要轮数一致。其他短跑保留但不统计。速度保留原测量条件，不跨硬件平均。RT-DETR 服务器结果需下载回 `runs/`，或者把脚本上传到服务器执行才能被扫描。重复执行会刷新汇总文件，不修改训练结果。

## RT-DETR 模型对比

新增 `run_rtdetr_batch.py`，可接入本轮已完成的 YOLOv12n 基线，自动继承各基线的种子、轮数和数据设置，逐次训练 RT-DETR-L 并导出配对统计。搭建逻辑、权重准备和运行命令见 [RTDETR.md](RTDETR.md)。默认只检查计划，加 `--run` 才训练；当前 YOLO 任务完成后再启动。

## 完整预训练模型补跑：seed 88、188

比较 YOLOv12n 与 YOLO-Master-N，使用独立入口 `run_paper_validation.py`。在服务器的项目根目录运行：

```bash
python scripts/run_paper_validation.py --data day --models both --seeds 88 188 --epochs 100 --batch 16 --imgsz 640 --workers 4 --device 0 --amp --run
```

共四次训练，顺序为：88 baseline → 88 Master → 188 baseline → 188 Master。各任务在独立进程中从原始预训练权重开始，保持 AdamW、lr0=0.001、momentum=0.937、100 轮、关闭早停；显式启用 AMP，与现有 seed42 结果一致。Master 的辅助损失系数仍为 1.0。`--seed` 与 `--seeds` 互斥；不指定时仍只跑 seed42。

将 `--run` 换成 `--dry-run` 可检查四项任务配置，不启动训练。输出使用新的 `runs/paper_validation/day_时间戳/` 目录，各任务保存独立结果，批次总表为该目录下 `training/experiments_summary.csv`。任务失败会停止后续训练，已完成结果保留；重新启动会创建新批次，不会自动跳过已完成任务。

服务器后台运行：

```bash
nohup python -u scripts/run_paper_validation.py --data day --models both --seeds 88 188 --epochs 100 --batch 16 --imgsz 640 --workers 4 --device 0 --amp --run > paper_seeds_88_188.log 2>&1 &
tail -f paper_seeds_88_188.log
```

## 日常实验入口

使用服务器上已配置好的 PyTorch/CUDA 环境，在项目根目录安装当前框架：

```bash
python -m pip install -e ./YOLO-Master
```

将 YOLOv8n 预训练权重放到 `weights/yolov8n.pt`，修改 `configs/train/experiment.yaml` 的日常参数，然后启动：

```bash
python scripts/train.py
```

`data` 选 day / night / mixed，`epochs` 控制总轮数。所有配置中的文件路径以项目根目录为基准（数据集 YAML 内的图片路径仍相对于该 YAML）。脚本按自身位置确定项目根目录，迁移到服务器不需要修改硬编码路径。

只检查配置、数据目录，不加载模型、不训练、不创建训练目录：

```bash
python scripts/train.py --dry-run
```

临时覆盖设置（不修改 YAML）：

```bash
python scripts/train.py --data night --epochs 200
python scripts/train.py --data mixed --batch 8 --device 0
```

`experiment` 选择三个实验之一，目前统一支持 YOLOv8n：

| experiment | 结构 | 损失 |
| --- | --- | --- |
| baseline | 原版 YOLOv8n | Box + 分类 + DFL |
| moe | YOLOv8n + MoE | Box + 分类 + DFL |
| moe_aux | 同一个 YOLOv8n + MoE | Box + 分类 + DFL + MoE 辅助项 |

日常只需要修改同一份 experiment.yaml 的 experiment、data、epochs 等字段，然后运行 `python scripts/train.py`。也可以临时覆盖：

```bash
python scripts/train.py --experiment moe
python scripts/train.py --experiment moe_aux
```

MoE 结构在 `configs/models/yolov8n-moe.yaml`，直接使用仓库 v0 对应的 `ES_MOE` 类。参考配置是 `YOLO-Master/ultralytics/cfg/models/master/v0/det/yolo-master-n.yaml`，仓库 `scripts/reproduce/README.md` 也将其列为 EsMoE-N 的复现配置。映射到 YOLOv8n 后，在 backbone 的 P2/P3/P4/P5 四个 C2f 阶段后各插入一个（新图层号 3、6、9、12），最后一个在原 SPPF 前，neck 不再增加 MoE。640 输入时，四处特征分别为 32×160×160、64×80×80、128×40×40、256×20×20。四个模块参数和路由独立；neck 的跨层连接使用增强后的 P3/P4 和经 SPPF 处理的 P5。

每个 ES_MOE 有 4 个深度可分离卷积专家，卷积核为 3/5/7/9；路由器使用全局平均池化、两层 1×1 卷积与 SiLU，通道压缩比 8，按样本选择 Top-2，非选中权重置零后重新归一化。专家输出加权求和后经过 BatchNorm+SiLU，没有旧方案的共享专家和残差分支。直接复用仓库内部实现，不另写论文公式版本。

训练时仓库 ES_MOE 计算全部专家，但只有 Top-2 的权重非零；这是权重稀疏，不是训练计算稀疏。验证/推理默认 `use_sparse_inference: false`，与仓库 `scripts/reproduce/_reproduce_common.py` 的默认稠密验证策略一致，仍使用 Top-2 权重。类内部的按样本稀疏推理实现保留；默认阈值 0.4 在启用稀疏推理时可能进一步裁掉第二个专家，因此不能直接切换后混用精度或速度结果。当前速度记录属于稠密执行，不代表稀疏部署加速。

这是 v0 ES-MoE 机制和阶段放置策略在 YOLOv8n 上的迁移：保留 YOLOv8n 的 C2f、SPPF、neck 和检测头，不是整套 YOLO-Master 网络或论文实验的严格复现。四处放置来自仓库配置，不代表已经证明是林麝数据的最佳数量。旧 SPPF 单模块、neck P3/P4 双模块均与当前结构不同；比较前须核对 experiment.json 中的 architecture 和 inserted_layers。当前架构名为 `yolov8n-backbone-p2-p3-p4-p5-esmoe`。

两份 MoE 实验的模型构建完全相同。ES_MOE 辅助项采用仓库的 GShard 风格负载均衡损失，经框架现有 EMA 归一化和总预算机制计入检测损失；此 ES_MOE 不额外加入旧 ModularRouterExpertMoE 的 Z-Loss。`aux_gain` 只对 moe_aux 生效；moe 强制为 0，不会因为修改 aux_gain 而误开启辅助损失。检测损失权重 box/cls/dfl 三者共用，保留 DFL，默认关闭自动辅助损失调度。

预训练加载不是简单按修改后的层编号匹配：先建立单类别 YOLOv8n，共有形状匹配的张量加载同一个 yolov8n.pt；类别变化导致不兼容的分类分支参数统一初始化。再把整份单类别模型的状态按明确层号映射复制到 MoE 模型，只有新 MoE 层独立初始化。逐项检查共有参数完全一致，两个 MoE 实验也使用相同种子构建。每次保存 pretrained_mapping.json，列出加载、随机初始化和层号映射情况。

仅加载预训练，不提供从头训练或断点续训入口。目前入口支持单张 GPU 或 CPU，不支持多卡。更换为 YOLOv8s/m/l/x 需要另行增加相应配置并验证映射，不能只改权重文件。

正式运行前还可用真实权重检查模型构建与映射，不进行训练：

```bash
python scripts/train.py --experiment moe --check-model
```

默认 `patience: 0` 关闭提前停止，跑完指定轮数；设为正整数可启用提前停止。当前配置明确使用 AdamW，初始学习率 0.001、momentum（beta1）0.9、warmup_bias_lr 0.0，其余保持原设置，作为优化器对照的试跑起点。此前 SGD 实验使用 lr0=0.01、momentum=0.937、框架默认 warmup_bias_lr=0.1。比较 MoE 收益时，各模型应使用同一套优化器配置，并区分新旧结果。

多个随机种子可在 experiment.yaml 中设置 `seeds: [42, 123, 2024]`，然后照常运行 `python scripts/train.py`。`seeds: null` 使用单个 `seed`。也可临时执行：

```bash
python scripts/train.py --seeds 42 123 2024
python scripts/train.py --seed 42
python scripts/train.py --seeds 42 123 2024 --dry-run
```

`--seed` 强制只跑一个种子，`--seeds` 覆盖配置中的种子列表，两者不能同时使用。多种子任务以独立进程依次运行，前一个结束后才开始下一个；每个种子都从原始预训练权重重新构建模型，结果各自保存。自定义 name 时自动追加 `_seed数字`。全部训练完成后自动打印并导出项目下所有已完成实验的总表；不会自动计算均值和标准差。某个种子失败则停止后续任务，已完成的结果保留。三个实验应使用同一组 seeds，训练总耗时大致随种子数量成倍增加。

每次训练自动生成独立目录 `runs/实验名_数据类型_seed42_时间/`；设置 name 可以指定目录名，已有目录由框架自动递增，避免覆盖。服务器本地时间用于目录时间戳。

固定批量任务：`run_moe_batch.py` 按顺序运行 moe 的 night、mixed，以及 moe_aux 的 day、night、mixed；每组种子为 42、1、88，共 15 次训练。其余参数沿用 experiment.yaml，支持命令行覆盖。启动前检查全部配置，任一训练失败立即停止，重新启动会从头执行，不自动跳过已完成项。

```bash
python scripts/run_moe_batch.py --dry-run
python scripts/run_moe_batch.py
# 后台执行，可按需要覆盖轮数、batch 和 GPU：
nohup python -u scripts/run_moe_batch.py --epochs 100 --batch 16 --device 0 > moe_batch.log 2>&1 &
tail -f moe_batch.log
```

最终权重仅保留 `weights/best.pt`、`weights/last.pt`。best 按验证集 mAP50-95 选择；last 对应最后完成的轮次。仓库内部训练期间会产生临时 `last_healthy.pt` 用于异常恢复，正常结束后由入口清理；异常中断时保留以便排查。不保存额外的 epoch*.pt。

保存框架生成的 args.yaml、results.csv 和图表；额外保存 experiment.json（实际参数、预训练权重与模型配置 SHA256、权重映射）、pretrained_mapping.json、experiment_source.yaml、dataset_source.yaml、model_source.yaml。dataset_source.yaml 是配置快照，其相对路径仍指向原 configs/datasets 位置，不能直接作为移动后的数据配置使用。MoE 实验的 results.csv 另有 mixture_aux_loss 列，moe 为零，moe_aux 在训练阶段计入辅助项；验证阶段不计算训练辅助项。

数据按现有视频划分，不重新拆分，不增加 test。夜间有 372 个没有对应图片的标注，未修改；混合数据按两目录图片数量自然合并，不额外平衡采样。

每次正常训练结束会打印汇总表，并在该次训练目录保存 `summary.csv`（Excel 可直接打开）和 `summary.json`。表头固定为：实验模型、场景、seed、epoch、best_epoch、precision、recall、map50、map50-95、训练耗时(s)、参数量、推理速度(ms/张)。场景由 data 自动转换为日间、夜晚、混合；epoch 是实际完成轮数，best_epoch 从 1 开始。四项指标统一取训练期间最佳验证轮次的同一组结果，以验证 mAP50-95 选优，并列时取最后一轮，与 best.pt 保存规则一致。数值为 0～1。框架训练结束后会重新验证权重，该次重验证不作为此表数据源，可能因验证精度设置不同有小幅差异。仅正常完成的训练生成汇总，中断的运行不会被汇总为完整实验。

新增记录口径：

- 训练耗时(s)：训练循环的实际耗时，包含每轮验证、保存权重；不包含模型和数据初始化、训练后的额外验证。
- 参数量：训练模型的全部参数个数，在层融合前统计；MoE 包含全部专家参数，不代表每张图片激活的参数量。
- 推理速度(ms/张)：最佳轮次验证时模型前向传播的平均每张图片耗时，越小越快；不包含预处理、损失计算和后处理。不增加额外测速运行。此处是验证批量下的平均耗时，不能当作 batch=1 的端到端延迟；比较时应保持硬件、imgsz、验证 batch、精度设置一致。summary.json 的 speed_context 记录这些测量条件，CUDA 设备额外记录显卡名称。

旧版 summary.json 仍可汇总，自动补出场景；未记录的耗时、参数量、速度在终端显示 N/A，CSV 留空，不推测补值。

调参记录：每次完成后的 summary.csv 及总表 experiments_summary.csv 额外包含 run_dir、计划轮数、实际优化器类、架构、权重/数据 YAML/模型配置 SHA256，以及 optimizer、lr0、lrf、momentum、weight_decay、warmup、patience、batch、imgsz、AMP、损失权重、MoE 辅助系数和常用增强参数。数据 YAML 的 SHA256 仅标识配置文件，不代表图片内容校验。完整训练参数在 summary.json 的 training_args 中记录。终端仅显示精简列，CSV 保留全部列。旧实验从各自 experiment.json 的 trainer_parameters 补回已记录参数，缺失项留空；不会读取当前配置推测历史参数。相同配置多次运行各占一行，不覆盖、不平均。单次训练后运行下面的汇总命令即可刷新总表，多种子入口会自动刷新。

汇总所有已生成报告的实验（无需 GPU，无需加载模型）：

```bash
python scripts/summarize.py
# 如果 experiment.yaml 的 project 改为其他目录：
python scripts/summarize.py --project runs
```

命令打印每次实验一行的总表，并保存 `runs/experiments_summary.csv`。同配置多次运行分别保留，不自动合并。建议正式实验采用多个 seed，另统计均值和标准差；同时保留数据划分、batch、imgsz、预训练权重、训练耗时和显卡信息，便于公平比较。现有 experiment.json/args.yaml 已记录大部分训练配置。

迁移到服务器时上传 configs/、scripts/、weights/、data/、YOLO-Master/，保持这些目录并列；不要只上传 YOLO-Master/。不需要上传本地 __pycache__、Ultralytics/、.runtime-deps/ 等运行缓存。

建议首次先跑 1 轮检查服务器环境（该次只用于检查流程，不参与正式对比）：

```bash
python scripts/train.py --experiment baseline --epochs 1 --name check_baseline
python scripts/train.py --experiment moe --epochs 1 --name check_moe
python scripts/train.py --experiment moe_aux --epochs 1 --name check_moe_aux
```

CPU 自检：`python scripts/test_experiments.py`。测试使用合成图片和随机生成的模拟源权重，覆盖初始化一致性、辅助损失开关、路由梯度、完整 1 轮训练和权重重载；不下载官方权重，不代表林麝数据的实际精度。测试需要已安装框架完整依赖。GPU、AMP 与服务器上的真实预训练文件需在服务器进一步确认。
