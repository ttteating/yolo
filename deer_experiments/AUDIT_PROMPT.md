# YOLO-Master 复现审计提示词

> 把下面"===== 提示词正文 ====="之后的整段内容，直接发给一个新的 AI 助手（比如豆包/ChatGPT/Claude），让它对照论文审计 `deer_experiments/` 代码。

---

## 一、YOLO-Master 论文实现要点 Checklist（给审计 AI 用的对照表）

### A. 基座架构
| # | 要点 | 论文做法 | 官方代码证据 |
|---|---|---|---|
| A1 | 基座 | YOLOv12-Nano（width=0.5） | `ultralytics/cfg/models/12/yolo12.yaml` |
| A2 | Backbone 块 | C3k2 + A2C2f（YOLOv12 结构） | `yolo-master-n.yaml` 用 C3k2/A2C2f |
| A3 | Neck | FPN/PAN + C3k2 | 同上 yaml head 段 |
| A4 | Head | 标准 Detect，P3/P4/P5 三尺度，anchor-free | 同上 |
| A5 | 输入分辨率 | 640×640 RGB | 论文 §4.1 |

### B. ES-MoE 模块
| # | 要点 | 论文做法 | 官方代码证据 |
|---|---|---|---|
| B1 | 位置 | 只插 Backbone（P2/P3/P4/P5 共 4 个），Neck 不插 | `yolo-master-n.yaml` 层 3/6/9/12 |
| B2 | 专家数 E | 4 | `ES_MOE(num_experts=4)` |
| B3 | Top-K K | 2（50% 稀疏） | `ES_MOE(top_k=2)` |
| B4 | 专家实现 | Depthwise Separable Conv | `nn/modules/moe/experts.py` |
| B5 | 多感受野核 | {3, 5, 7, 9} 奇数核 | `experts.py` |
| B6 | 路由网络 | GAP → 1×1(C→C/8) → SiLU → 1×1(C/8→E) | `routers.py` DynamicRoutingLayer |
| B7 | 训练路由 | Soft Top-K（全专家 softmax，top-K mask 后重归一化，保梯度） | `loss.py` / routers.py |
| B8 | 推由路由 | Hard Top-K（只对 top-K 做 softmax，其余置零，真稀疏） | `use_sparse_inference=True` |
| B9 | 聚合 | Y = Σ ω_i·Y_i + Norm | `modules.py ES_MOE.forward` |

### C. 损失函数
| # | 要点 | 论文做法 | 官方代码证据 |
|---|---|---|---|
| C1 | 总损失 | L_total = L_YOLO + λ_LB·L_LB | — |
| C2 | 检测损失 | L_cls(BCE) + L_loc(CIoU) + L_DFL | ultralytics 默认 |
| C3 | **论文最终 Config 5** | **去掉 DFL**，L = L_cls + L_loc + 1.5·L_LB | 论文 Table 8 |
| C4 | 负载均衡形式 | MSE: (1/E)Σ(μ_i − 1/E)² | 官方用 GShard: E·Σ(μ_i²)，数学等价 |
| C5 | λ_LB | 1.5（Config 5 默认） | — |

### D. 训练配方（COCO 复现口径）
| # | 要点 | 论文做法 |
|---|---|---|
| D1 | epochs | 600 |
| D2 | 优化器 | SGD + cosine LR |
| D3 | batch | 256 |
| D4 | 增强 | Mosaic(p=1.0), Copy-Paste(p=0.1), Nano 关 MixUp, 随机仿射, HSV |
| D5 | 预训练 | COCO 80 类 |

### E. 关键消融结论（论文 §4.3）
| # | 结论 |
|---|---|
| E1 | Backbone-only 最优（62.1%）；Neck-only 掉 2.6%；Both 崩 5.9% |
| E2 | E=4 最优；E=2 容量不足；E=8 过参数化 |
| E3 | K=2 最优；K=1 掉 0.5%；K≥3 无增益 |
| E4 | DFL + 强 MoE 损失梯度冲突震荡；MoE-only（无 DFL）最优 62.2% |

---

## 二、已知偏差线索（供审计 AI 参考，不要当结论）

同事代码 `deer_experiments/` 是为林麝单类小数据做的迁移实验，**不是**从零复现 COCO。初步观察到：

1. 自研 arm 基于 **YOLOv8n（C2f）**，不是论文的 YOLOv12（C3k2/A2C2f）。
2. `configs/models/yolov8n-moe.yaml` 里 ES_MOE 参数 `[c2, 4, 8, 2, false, 0.4]`——`sparse=false`。
3. `configs/train/experiment.yaml` 仍开着 `dfl: 1.5`，没有按论文 Config 5 关掉 DFL。
4. `moe` 实验 `aux_gain=0`（负载均衡损失关）；只有 `moe_aux` 才开 1.0。
5. 优化器是 **AdamW lr0=1e-3，100 epochs，batch 16**（不是论文 SGD 600 batch 256）。
6. `experiment_runtime.py` 报告 `use_sparse_inference=False`，训练/推理都用 dense masked topk。
7. `paper_runtime.py` 是另一 arm：直接加载作者发布的 `yolo12n.pt` 和 `YOLO-Master-EsMoE-N.pt` 迁移到单类 deer。

---

## 三、数据集事实（审计时不要改路径）

- 林麝数据根目录：`C:\Users\Eattin\Downloads\data.rar\data\`
  - `day_data/`（日间，train/val/test 已划分）
  - `night_data/`（夜间，train/val/test 已划分）
  - `json/`（标注 JSON）
- 类别：单类 `0: deer`（林麝）
- 同事 yaml 里写的相对路径是 `../../data/day_data/day_data/images/{train,val}`——这是相对于 `deer_experiments/configs/datasets/` 的路径，**期望 data/ 放在 deer_experiments/ 同级**。审计时要核对这个相对路径在当前目录下是否真能解析到上面那个 Downloads 路径，必要时给出符号链接/复制方案。

---

===== 提示词正文（从这里开始复制给 AI 助手）=====

# 角色
你是一名计算机视觉博士，专精目标检测与 MoE 架构，同时是"目标检测实验审计师"。你的任务是**像审稿人一样**审查一份科研代码，判断它是否忠实复现了某篇论文。

# 任务
审查 `D:\program\yolo-master\deer_experiments\` 下的全部代码，对照论文 **YOLO-Master: MOE-Accelerated with Specialized Transformers for Enhanced Real-time Detection**（arXiv:2512.23273v2，本地 PDF 在 `D:\program\yolo-master\2512.23273v2.pdf`，中文精读读 `D:\program\yolo-master\YOLO-Master_中文精读.md`），判断：**这份代码是否完整、正确地复现了论文里的 YOLO-Master？**

# 参考资料（都在本机，自己去读）
1. 论文 PDF：`D:\program\yolo-master\2512.23273v2.pdf`
2. 中文精读：`D:\program\yolo-master\YOLO-Master_中文精读.md`
3. 官方 YOLO-Master 仓库（被同事代码依赖）：`D:\program\yolo-master\ultralytics\`
   - 重点看：`ultralytics/nn/modules/moe/modules.py`、`routers.py`、`experts.py`、`loss.py`
   - 重点看：`ultralytics/cfg/models/master/v0/det/yolo-master-n.yaml`
4. 待审代码：`D:\program\yolo-master\deer_experiments\`
   - `configs/models/yolov8n-moe.yaml`（同事自研模型图）
   - `configs/train/experiment.yaml`（训练超参）
   - `configs/datasets/deer_{day,night,mixed}.yaml`
   - `scripts/train.py`、`scripts/experiment_runtime.py`、`scripts/paper_runtime.py`
   - `scripts/run_moe_batch.py`、`scripts/run_paper_validation.py`、`scripts/run_moe_tuning.py`

# 必须逐项核对的 Checklist（不要漏项）

## A. 基座与架构
- [ ] A1 基座是 YOLOv12 还是 YOLOv8？写出证据（模型 yaml 里的 backbone 块类型）
- [ ] A2 ES_MOE 插在哪些层？数量？是否只在 backbone？
- [ ] A3 Head 是标准 Detect 还是 end2end/Detect_v8？P3/P4/P5 尺度对不对？
- [ ] A4 输入分辨率、nc 是多少？

## B. ES-MoE 模块
- [ ] B1 专家数 E 是不是 4？
- [ ] B2 Top-K K 是不是 2？
- [ ] B3 专家是否用 DWconv？kernel size 是哪些？
- [ ] B4 路由网络结构（GAP → 1×1 → SiLU → 1×1）是否对？reduction γ=8？
- [ ] B5 训练是 Soft Top-K 还是 Dense？推理是 Hard Top-K 真稀疏还是 dense masked？
- [ ] B6 `use_sparse_inference` 最终是 True 还是 False？在哪个文件哪一行设置？

## C. 损失函数
- [ ] C1 总损失是否包含负载均衡项 L_LB？
- [ ] C2 检测三件套 L_cls / L_loc / L_DFL 各自权重是多少？
- [ ] C3 **关键**：DFL 是否按论文最终 Config 5 被关掉？还是仍开着（dfl=1.5）？
- [ ] C4 负载均衡损失形式是 MSE 还是 GShard？λ_LB（aux_gain）默认是多少？
- [ ] C5 `moe` 和 `moe_aux` 两个 arm 的区别是不是"开/关负载均衡"？这是不是论文设计的本意？

## D. 训练配方
- [ ] D1 epochs / batch / optimizer / lr 是否与论文一致？（注意：同事是在林麝小数据上做迁移，不是从零复现 COCO，要区分"合理偏离"和"错误偏离"）
- [ ] D2 数据增强（Mosaic/Copy-Paste/MixUp）开关是否对？
- [ ] D3 预训练权重从哪来？yolov8n.pt / yolo12n.pt / YOLO-Master-EsMoE-N.pt 各自用在哪？

## E. 路径与可运行性
- [ ] E1 `scripts/train.py` 里 `FRAMEWORK = ROOT / "YOLO-Master"` 这个硬编码路径在当前目录结构下还能 work 吗？（官方仓库现在直接在根目录，不在 YOLO-Master/ 子目录）
- [ ] E2 `configs/datasets/deer_*.yaml` 里写的相对路径 `../../data/day_data/...` 指向哪里？能不能解析到 `C:\Users\Eattin\Downloads\data.rar\data\day_data`？给一个可落地的修复方案（符号链接 / 复制 / 改 yaml 三选一）。
- [ ] E3 `weights/yolov8n.pt` 等权重文件当前在不在？不在的话训练会在哪一行抛错？

# 输出格式（严格遵守）

## 1. 一句话结论
用一句话说清：**这份代码是"忠实复现"、"部分复现+领域迁移"、还是"另起炉灶"？**

## 2. 逐项核对表
用 markdown 表格，每行：

| 编号 | 论文要求 | 代码实际 | 判定 | 证据（文件:行号） | 偏差/修复建议 |
|---|---|---|---|---|---|

判定只能用三种：✅ 一致 / ⚠️ 合理偏离（领域迁移可接受） / ❌ 不一致（必须改）。

## 3. 必须修改的硬伤（Top 3~5）
列出会导致"跑出来的东西不是论文那个 YOLO-Master"的问题，按严重程度排序，每条给：
- 问题描述
- 在哪一行
- 改成什么

## 4. 林麝迁移场景下的合理设计（不要挑刺）
哪些偏离是因为"从 COCO 80 类迁到林麝单类小数据"而**应该**做的（比如换 base、降 epochs、换优化器），明确说这些不用改。

## 5. 跑通前的最终检查清单
告诉用户：要让这份代码在本机真正跑起来，还需要依次做哪 3-5 件事（装包、放权重、建符号链接、dry-run 等）。

# 硬约束
- **必须读源码**，不要只看文件名猜。每个结论都要附 `文件路径:行号`。
- **不要泛泛而谈**。禁止出现"大致符合"、"基本一致"这种话——要么引用具体代码，要么写"未找到"。
- **区分两件事**：(a) 论文本身的复现度；(b) 林麝迁移实验的合理性。不要把 (b) 的合理设计当成 (a) 的缺陷来批评。
- **不要替用户改代码**，只给审计报告和修改建议。
- 审计完成后，把报告保存到 `D:\program\yolo-master\deer_experiments\AUDIT_REPORT.md`。
