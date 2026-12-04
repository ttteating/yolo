# 作者完整预训练模型在林麝数据上的对照

只先跑原版 YOLOv12n 并开启 AMP：`python scripts/run_paper_validation.py --models baseline --amp --run`。
此时不会加载或检查 Master 权重。`--models master` 只选择作者模型，默认 `--models both` 选择两者。
`--amp` 开启混合精度，省略或 `--no-amp` 关闭；此命令行选项优先于原始配置。

方案一：原版 YOLOv12n 和作者 YOLO-Master-EsMoE-N 各加载自己的完整预训练权重，分别微调一次。
这是整体模型迁移对照，不是“只增加 MoE”的消融，也不是论文原始数据和训练过程的严格复现。
作者权重不能保证就是论文实验的同一份文件。两份权重的训练经历可能不同。

## 上传与权重

在服务器原项目中更新以下文件，保留已有 YOLO-Master/、数据及数据划分：

- scripts/run_paper_validation.py
- scripts/paper_runtime.py
- scripts/experiment_results.py
- scripts/PAPER_VALIDATION.md

还需保留原有 scripts/train.py 和 scripts/summarize.py（新入口复用路径与汇总工具）。
不要上传本机 dry-run 生成的运行目录；其中配置含本机绝对路径。在服务器重新运行入口生成即可。

从对应发布页下载权重，放置为：

| 模型 | 项目内路径 | 来源 |
| --- | --- | --- |
| YOLOv12n | weights/yolo12n.pt | [Ultralytics 官方 assets](https://github.com/ultralytics/assets/releases) |
| YOLO-Master ES-MoE Nano | weights/YOLO-Master-EsMoE-N.pt | [作者发布页](https://github.com/Tencent/YOLO-Master/releases/tag/YOLO-Master-v26.02) |

可在服务器项目根目录下载：

```bash
mkdir -p weights
curl -fL --retry 3 https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo12n.pt -o weights/yolo12n.pt
curl -fL --retry 3 https://github.com/Tencent/YOLO-Master/releases/download/YOLO-Master-v26.02/YOLO-Master-EsMoE-N.pt -o weights/YOLO-Master-EsMoE-N.pt
```

入口不会自动下载或用随机权重替代缺失文件。可用 --baseline-weights、--master-weights 指定其他本地路径。
文件名不能证明结构匹配：代码核对 checkpoint 的 backbone/head 配置、Nano 通道、检测头、ES_MOE 数量和参数兼容性。
不匹配就停止，不会自动改成其他版本。权重文件哈希记录在每次运行的 experiment.json 中。

## 先检查，再训练

在服务器项目根目录执行：

```bash
# 只检查配置和数据目录，不加载权重
python scripts/run_paper_validation.py --dry-run

# 加载两份权重，验证结构及单类别迁移，不训练
python scripts/run_paper_validation.py --check-model

# 先检查两份权重，再依次完成两次训练
python scripts/run_paper_validation.py --run
```

默认日间、seed=42、100轮、batch=16、640像素、GPU 0；两次相同 AdamW、lr0=0.001、
beta1=0.937、weight_decay=0.0005、3轮预热、warmup_bias_lr=0、线性衰减、lrf=0.01、禁用早停。
学习率是共同起点，没有宣称适合 YOLOv12/Master 的最优学习率。两次统一 amp=false，避免之前的混合精度恢复问题。
其余设置继承 configs/train/experiment.yaml；不会修改旧实验配置或旧训练入口。

例如显存不足时，两次一起调小 batch：

```bash
python scripts/run_paper_validation.py --batch 8 --run
```

可用 --data night/mixed、--epochs、--seed、--lr0、--device、--imgsz、--workers 覆盖；
这轮建议先维持默认日间单种子两次，不自动追加多种子任务。

## MoE、初始化与验证行为

- Master 使用仓库 v0/det/yolo-master-n.yaml 对应结构：主干四处 ES_MOE，保留作者特征融合结构；没有改回 YOLOv8。
- 专家、路由器与其余所有形状匹配的参数都从各自完整 checkpoint 加载并逐张量核对，不重新随机初始化专家。
  加载时直接保留 checkpoint 内的四个完整 ES_MOE 模块，避免发布版本与当前构造器的路由层编号/尺寸差异。
  所有源 MoE 状态张量均核对无丢失；--check-model 额外执行一次64×64合成输入前向，检查输出有限。
  这不保证当前仓库类方法与发布时完全一致，也不替代真实数据验证。
- COCO 多类别改为 deer 单类别，分类分支中形状不兼容的参数重新初始化，其余任何参数缺失或形状不符都会报错。
- Master 保留辅助负载均衡损失，默认 moe_aux_gain=1.0（可用 --aux-gain 修改）；baseline 无 MoE 损失。
  不额外跑一组“Master 去除 Aux”，不新增自定义损失。自动 MoE 调度禁用；损失细节以本地仓库实现为准。
- 遵循作者仓库 scripts/reproduce/_reproduce_common.py 的修正，在 live model 和 EMA 上关闭 use_sparse_inference，
  验证与训练使用相同的完整专家计算/Top-K 权重路径。作者代码指出稀疏验证路径会出现精度异常。
  因此该次速度是这个验证路径的速度，不能用于证明论文的稀疏加速。

## 保存结果

每批创建新的 runs/paper_validation/day_<时间>/：

- plan.json：两次任务、参数、执行状态；失败停止，已完成的结果保留并汇总。
- configs/：服务器本次生成的两份实际配置。
- training/<模型名>/：best.pt、last.pt、逐轮 results.csv、曲线和 summary.csv/json。
- experiment.json、pretrained_mapping.json：权重、配置与代码指纹、实际优化器、预训练迁移记录。
- training/experiments_summary.csv：批次汇总，训练结束自动生成。模型名与此前 YOLOv8 结果区分。

比较最佳验证轮的 mAP50–95，附带 mAP50、precision、recall、参数、耗时；不将验证集指标称为独立测试集指标。
这是单种子初筛。检查曲线和数值稳定性后，再判断是否值得追加实验。

## 本地检查边界

本地测试使用合成 checkpoint 检查完整保存/加载、专家和路由参数精确迁移、单类别改造、错误模型拒绝及 EMA 验证设置。
没有下载真实公开权重，也没有完成真实 GPU 微调。服务器必须先通过 --check-model；若作者发布权重与当前仓库配置不同，
保留错误信息再核对，不能跳过检查。

```bash
python scripts/test_paper_validation.py
python scripts/test_result_exports.py
```
