# OCDet 中心热图在 YOLOv8n + RST 林麝检测中的集成方案

2026-12-12 · 基线为单类 `Moschus berezovskii`、960 输入、P3/P4 RST、三尺度框检测。本文中的训练参数和上线门槛是首轮工程设定。基线数字、图像统计和候选覆盖率来自本地实测，改造后的精度与延迟需要按第 5 节验收。

## 1. OCDet 实现核对

通读了实现指南 §0–14，并针对默认 COCO 80 类 OCDet-S，沿训练、GT 生成、模型、损失、评估与单图推理走查了分支。OCDet 的任务输出是每类中心点，输入 GT 框用于提供形状先验和评估尺度。下表的 MobileNet 小型内部规格用仓库自带的同族 Small 镜像说明，默认运行实际构建的是 timm 1.0.9 模型。FPN 外部实现按 MMSeg API 展开。本机现装 timm 缺少该模型且无 mmseg，因此 OCDet 全图形状是源码推导，YOLO 基线形状则已用实际 forward 确认。[实现指南](../RST/OCDet_implementation_guide.md) · [论文](../RST/OCDet.pdf) · [官方模型](../ocdet-master/models/fpn.py#L14) · [Small 镜像](../ocdet-master/models/mobilenetv4.py#L255) · [依赖版本](../ocdet-master/requirements.txt) · [MMSeg FPN](https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/mmseg/models/necks/fpn.py) · [MMSeg FPNHead](https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/mmseg/models/decode_heads/fpn_head.py)

### 1.1 从 RGB 到中心 logits

记 `C×S` 为 `[B,C,S,S]`。默认 S 的 `fpn_type=mm` 由 `OCDFPN` 构造器默认值生效。当前 `build_model` 的 `arch=fpn` 分支没有传入 YAML 的 `fpn_type`。做其他 FPN 消融前，应检查入口是否实际切换到目标模块。

| 层 | 主路径与形状（320 输入） |
|---|---|
| 输入 | RGB 双线性缩放或训练裁剪到 320×320，经 ImageNet mean/std 归一化，`3×320` |
| Stem | Conv3/s2-BN-ReLU，`32×160`，FPN 不取该输出 |
| s4 | 融合倒残差的 Conv3/s2 到 `32×80`，再 PW1 到 `32×80` |
| s8 | 融合倒残差的 Conv3/s2 到 `96×40`，再 PW1 到 `64×40` |
| s16 | UIB 首块 DW5/s1 `64×40` → PW扩展 `192×40` → DW5/s2 `192×20` → PW投影 `96×20`。三个 IB 各走 `96→192→192→96`，DW3，尺寸 20。末 UIB 走 DW3 `96×20` → PW `384×20` → PW `96×20` |
| s32 | UIB 首块 DW3/s1 `96×20` → PW `576×20` → DW3/s2 `576×10` → PW `128×10`。其后五块的扩展宽度依次 512/512/384/512/512，空间均为 10，块末回到 128。双 DW 的核依次为 5/5、无/5、无/5、无/5、无/3。末 PW 到 `960×10` |
| FPN lateral | 从 s4/8/16/32 取 32/64/96/960 通道，四个 1×1 各变 64。按 10→20→40→80 逐层上采样并与 lateral 加和。默认 MMSeg FPN 的 `upsample_cfg=nearest`，各级再走 3×3 卷积输出 `64×80/40/20/10` |
| FPNHead s4 | 一组 3×3 Conv-BN-ReLU 得 `32×80` |
| FPNHead s8 | 一组 3×3 得 `32×40`，双线性 2× 得 `32×80` |
| FPNHead s16 | 3×3 得 `32×20`，上采样到 40，3×3 后上采样到 80 |
| FPNHead s32 | 3×3 得 `32×10`，按 10→20→40→80 共三组卷积＋上采样 |
| 输出 | 四路逐元素求和得 `[B,32,80,80]`。dropout=0。MMSeg `cls_seg/conv_seg` 用 1×1 映射到 `[B,80,80,80]`。单类为 `[B,1,80,80]` |

卷积可写为 `z_c(u,v)=b_c+Σ_{k,i,j}W[c,k,i,j]F_k(u+i,v+j)`，最后一层每个类别具有自己的投影，随后逐像素 `p=sigmoid(z)`。DW 卷积只在对应输入通道聚合空间邻域，PW 执行通道混合。Small 规格里的 UIB 在同宽同尺度时使用残差，降采样块由中间 DW 改变空间分辨率。OCDet-N 默认取最后三级，几何输出为 40×40，虽然本地 N YAML 的 `stride: 4` 字段仍写 4。FPN 的实际空间尺寸由输入级决定。S 配置为 batch 128、24 epoch、AdamW、lr=7.3e-5、wd=3e-5、betas=(0.931,0.997)、cosine、深监督关闭。指南列出的论文 batch 64 等设置属于另一口径。训练循环常规 AdamW 更新，无独立 EMA 更新。验证和单图推理走单尺度输入。[构建器](../ocdet-master/build.py#L87) · [模型](../ocdet-master/models/fpn.py#L182) · [S 配置](../ocdet-master/configs/cmap_c80/ocdet-s.yaml) · [N 配置](../ocdet-master/configs/cmap_c80/ocdet-n.yaml) · [训练循环](../ocdet-master/engine.py#L185)

### 1.2 GT 热图和训练张量

连续数学式为 `GC=(min(l,r)/max(l,r))^η (min(t,b)/max(t,b))^φ`，框外为 0，默认 `η=φ=0.5`。官方生成器以框内像素中心采样，零基局部坐标 `(i,j)` 对应 `l=i+0.5,r=w-i-0.5,t=j+0.5,b=h-j-0.5`。对每个框的数组做 `(G-min)/(max-min)`，极差为零时保留原值。偶数宽高会产生并列峰，例如 2×2 原值恒为 1/3。局部极小值通常落在角上；生成器直接使用 `get_centerness`，指数消融函数需显式启用并生成匹配目录。

| 步骤 | 输入 → 输出 | 边界与分支 |
|---|---|---|
| 读取标注 | 原图和 COCO `[x,y,w,h]` → box patch | 跳过 `iscrowd`。原图坐标及长宽分别 Python `round`，任一长宽 <1 跳过。右/下越界缩短宽高，常规路径假定左/上有效。复用时应先四边裁剪并二次检查正面积 |
| 生成原图图层 | `(bh,bw)` centerness → `[80,H_orig,W_orig]` | 框半开切片；同类用 `np.maximum`；异类独立；可乘 COCO 实例二值 mask。max 保留各自的局部高响应，重叠时由数值决定归属 |
| 直接生成低分辨率 | 同样的标注 → `[80,H_t,W_t]` | 坐标和长宽用各自轴比例独立取整。缩放后长或宽 <1 时将裁剪后的 `(round(xW_t/W),round(yH_t/H))` 置 1，该位置来自左上坐标。若用 segmentation，以 nearest 缩放框内 mask |
| 持久化和加载 | 每类非全零图乘 255 转 uint8 PNG，回读除以 255 | 主图缺文件报错，低分辨率可保持零图。样本只读取出现类别再恢复完整通道，空标注回填全零 |
| 训练增强与 GT | 原图/原图热图/boxes 同步增强 → `[B,C,320,320]` | Rotate ±30° p=.25、RandomScale ±.25 p=.25、水平/垂直翻转 p=.5/.25、随机裁剪 scale [.8,1]。bbox min_visibility=.3、min_area=1。训练裁剪能改变有效目标与中心 |
| 原始输出监督 | 可选 `_r80` GT 和 `[B,C,80,80]` logits | replay 去掉 RandomScale、Resize、RandomResizedCrop。代码写死 80，移植到 N 时要改尺寸。主路将 logits 双线性对齐 320，`align_corners=False` |
| 损失组合 | `L=L320 + L80`，关闭深监督时只有 `L320` | 两项系数都是 1，空间求和让两路实际贡献不同。验证损失使用主路 |

  [生成器](../ocdet-master/datasets/generate_gt_heatmap_ocdet_coco.py#L50) · [数据加载](../ocdet-master/datasets/dataset.py#L174) · [增强](../ocdet-master/datasets/dataset.py#L353) · [训练与验证](../ocdet-master/engine.py#L185)

### 1.3 BCFL 公式、权重与采样

令 `z` 为 logit，`p=σ(z)`，`y∈[0,1]`。逐像素损失为

```text
BCE(z,y) = softplus(z) - y·z
a(y) = α·y + (1-α)·(1-y)
ℓ(z,y) = a(y)·|p-y|^γ·BCE(z,y)
L = Σ_{b,v,u} (1/C)·Σ_c ℓ(z[b,c,v,u], y[b,c,v,u])
```

代码用稳定的 BCE-with-logits，符号等价于负对数似然。指南 §5.1 的 BCFL 文本公式漏了负号。默认 γ=2，COCO S 用 α=.984，对 `y=0,.5,1` 的系数为 .016/.5/.984，端点比 61.5。Person 配套选取 α=.964，对应 .036/.5/.964。若传入 α<0，则跳过类别平衡因子。在线训练对整图连续标签计算，无随机正负抽样、top-k、OHEM 或 0.6 二值切换。难负样本由 `p²` 自然加权，例如同为背景时 p=.5 和 p=.1 的调制因子相差 25 倍。离线 notebook 扫 `y>t`，记录 `pos_weight=A/P_t` 及 `α=1−P_t/A`，`A` 为该统计所覆盖的总像素。它与 loss 注释中的 `1−P/N` 存在分母差异。0.6 是指南所述选取阈值，应保留在频率统计配置中。生成和加载的 uint8 量化也应计入复现实验口径。[BCFL 源码](../ocdet-master/utils/losses.py#L68) · [α 统计](../ocdet-master/stats/get_pos_weight.ipynb) · [损失绑定](../ocdet-master/build.py#L176)

### 1.4 解码、峰值抑制和距离评价

1. `predict_one_image`、`val_step/evaluation` 把低分辨率 logits 先按双线性升到 320×320，再 sigmoid、搬到 CPU，逐类处理 `[H,W]`。返回 `[K,2]` long 坐标 `(row,col)=(y,x)`，空结果形状为 `[0,2]`。可在相同位置取概率。恢复原图时分别乘 `W_orig/W_resized`、`H_orig/H_resized`。官方输入通过直接 resize；林麝项目用 letterbox，必须先减 padding 再除 gain。
2. `peak_local_max` 默认 footprint 是 `(2d+1)²`，d=3 时为 7×7；`ndi.maximum_filter(mode='nearest')` 后以相等判定局部最大，使用严格 `p>threshold`。`threshold=max(abs,rel·max(p))` 在有相对阈值时生效，二者同时缺省时用图最小值作为绝对阈值。非单点全局平图不出峰。单点 footprint/单元素图直接阈值化，d<1 给出提示。泛型函数默认可去边界，实际 `get_centroid_coordinates_from_map` 显式 `exclude_border=False`。如果映射高或宽为 1，包装层的 `squeeze()` 有降维风险，应在移植中显式保留二维。
3. 候选稳定地按降分排序，等分维持 `nonzero` 行优先顺序。KD-tree 查邻域后用 Chebyshev 距离贪心保留，删除 `dist<d` 的低优先级候选；若两峰分高低，max filter 本身可能把距离等于 d 的低峰消掉。可关闭 spacing 或设置 `num_peaks`。两实例共享单一像素或一方在另一方的最大值 footprint 内均会降低双峰召回。官方 d=3 的单位是**实际送入峰值函数的图的像素**，上述推理链是 320 图像素。论文 Appendix E 报 0.3，未给出可以与实现直接换算的口径。推理 CLI 的显式参数可以覆盖 YAML；复现实验应固定调用入口与有效参数。
4. 官方 Hungarian 按 `L2(预测点,GT点)+L1(p_pred,y_gt)`，预测分数和 GT 热图采样都来自相同分辨率。GT 坐标为 COCO box 中心 round，真实采样值可小于 1。匹配后以**完整框对角线** `D=√(w²+h²)` 归一化，接收 `dist≤D`。每图/类令 `n=max(#GT,#pred)`，`CP=n−#合格匹配`，`MD=Σ合格 dist/D`，跨样本累加后用累计 n 归一化，`CAS=1−(ΣCP+ΣMD)/Σn`。官方 PR 按剩余匹配计 TP、未匹配预测计 FP，且主评估只遍历图中有 GT 的类。指南里的半对角线、按图平均、框内 TP 公式与这一代码路径有差异。CAD 分尺度实现还应复核有效 GT 索引映射。此处 CAS 作为中心诊断，发布采用完整的框级误检漏检统计。

  [单图推理](../ocdet-master/predict.py#L95) · [峰值实现](../ocdet-master/postprocessing/find_peaks.py#L191) · [中心入口与 CAD](../ocdet-master/metrics/cad.py#L8) · [匹配器](../ocdet-master/postprocessing/hungarian.py#L54) · [聚合](../ocdet-master/engine.py#L564)

## 2. 林麝数据和基线

### 2.1 数据审计

读取 RST 历史评估的 split 42/88/123 共 556/554/558 张。跨 split 按解析后的绝对路径取并集，共 1,362 图、1,935 个有效框、1,362 份标注，图像序列及相似帧统计仍按 clip 聚类处理。输入尺寸按 960 和 YOLO letterbox 增益计算。主小目标口径为 `w<32 且 h<32`；同时报告 `w·h<1024` 以识别长条框。直接审计结果见 JSON。[图像审计数据](center_scene_audit.json) · [脚本](audit_center_scene.py) · [历史评估目录](../RST/rst_test_evaluation_20261204/evaluation_report.md)

| 指标 | 实测 |
|---|---:|
| 原图两边 <32 / 面积 <1024 | 0 / 0 |
| 960 输入两边 <32 | 5/1,935（0.26%），三个 split 分别 2/799、3/798、1/778 |
| 960 输入面积 <1024 | 19/1,935（0.98%） |
| 960 输入框长边 [0,8) / [8,16) / [16,32) / [32,64) / ≥64 | 0 / 0 / 5 / 308 / 1,622 |
| 单目标 / 多目标 / 无目标图像 | 802（58.88%）/ 513（37.67%）/ 47（3.45%） |
| 密集图 / 相邻实例 / 相邻对 | 160/1,362（11.75%）/ 154/1,935（7.96%）/ 78/737（10.58%） |
| 全部同帧 pairs，中心 L∞ 距离 <8 / [8,16) / [16,32) / ≥32 | 0 / 1 / 9 / 727 |
| 相邻对的同格（s4 / s8） | 0 / 0 |
| 相邻对中心格 L∞ 距离 ≤1（s4 / s8） | 0 / 1 |
| GT 对 IoU≥.7 | 0/737 |

相邻对定义为 `IoU≥0.10 或中心 L∞≤16 输入像素`，相邻实例参与至少一对。密集图定义为有 ≥3 个有效 GT 或至少一对相邻目标。同一对可以同时满足两个条件。GT 的 IoU 和候选框的 IoU 有不同的含义，后处理漏失以实际候选覆盖率判定。

用 CIELAB 框芯与局部背景环的中位值估计显著性。审计对长边超过 640 的图做 AREA 降采样，取框中间 50%×50%、外扩 25% 宽高的邻域，背景排除所有 GT 框，要求框芯 ≥16 像素、邻域 ≥32 像素。用 OpenCV float Lab 计算 `ΔE76` 和 `|ΔL*|`。框芯可能包含地面、阴影、栏杆或另一个目标。本次覆盖 1,935/1,935 框，全体 ΔE P10/P50/P90=2.92/12.13/27.99，ΔE<10 为 808（41.76%），|ΔL*|<10 为 935（48.32%）。如需毛皮本身统计，按曝光、距离和相邻状态分层，从至少 200 个独立实例制作可见毛皮 mask，排除背景环中未标动物，重复同一指标并报告 clip bootstrap 区间。

| 文件夹来源 | 帧数与占比 | 图像灰度中位数 P10/P50/P90 | 近灰度帧比例 | 框芯 ΔE 中位数 / ΔE<10 |
|---|---:|---:|---:|---:|
| 白天室内 | 286 / 21.00% | 52/77/98 | 31/286（10.84%） | 11.43 / 152/337（45.10%） |
| 白天室外 | 472 / 34.65% | 94/101/107 | 0 | 21.21 / 78/736（10.60%） |
| 夜晚室内 | 294 / 21.59% | 63/77/90.7 | 224/294（76.19%） | 5.39 / 327/423（77.30%） |
| 夜晚室外 | 310 / 22.76% | 80/85/89 | 0 | 8.56 / 251/439（57.18%） |

近灰度定义为 RGB 通道极差的 P95≤3，图像整体低亮度按灰度中位数<40 定义，本次 0/1,362。夜晚室外有颜色且仍有低显著性。文件夹和图像像素可以说明采样构成。准确 24 小时曝光占比、IR 模式和晨昏边界需要摄像头元数据，本次 EXIF 原始拍摄时间覆盖为 0/1,362，文件名也有缺时间的条目。以 `camera_id,clip_id,start_utc,frame_pts_ms,timezone,illumination_mode,operational_seconds` 建清单，逐帧用起始时间加 PTS 转相机当地时间。报告逐小时 0–23 的采样帧数、在线时长、按在线时长归一的事件率，另按 RGB 日间/晨昏/补光、IR、未知出表；黄昏和黎明可按当地太阳高度 −6° 至 +6° 标记。时间缺失单列，未知模式用发射器日志回填，不从灰度推定。

### 2.2 现有模型逐层形状

`n=[depth=.33,width=.25,max_c=1024]`，`DetectionModel(...,nc=1)` 覆盖 YAML 的 80 类。下列 0–24 层均用本机模型 forward 验证。形状省略 batch。Conv 为 Conv-BN-SiLU，C2f 先投影并拆分，串联 bottleneck 后沿通道拼接并投影；backbone C2f 内部开 shortcut。SPPF 把连续三次 k=5 的池化及原投影拼接后再投影。

| 层 | 模块、输入 | `C×H×W` |
|---:|---|---|
| 0 | Conv3/s2 RGB | 16×480×480 |
| 1 | Conv3/s2，0 | 32×240×240 |
| 2 | C2f×1，1，骨干 P2 | 32×240×240 |
| 3 | Conv3/s2，2 | 64×120×120 |
| 4 | C2f×2，3，骨干 P3 | 64×120×120 |
| 5 | Conv3/s2，4 | 128×60×60 |
| 6 | C2f×2，5，骨干 P4 | 128×60×60 |
| 7 | Conv3/s2，6 | 256×30×30 |
| 8 | C2f×1，7 | 256×30×30 |
| 9 | SPPF，8，骨干 P5 | 256×30×30 |
| 10 | nearest×2，9 | 256×60×60 |
| 11 | Concat(10,6) | 384×60×60 |
| 12 | C2f×1，11 | 128×60×60 |
| 13 | nearest×2，12 | 128×120×120 |
| 14 | Concat(13,4) | 192×120×120 |
| 15 | C2f×1，14，颈部 P3 | 64×120×120 |
| 16 | Conv3/s2，15 | 64×60×60 |
| 17 | Concat(16,12) | 192×60×60 |
| 18 | C2f×1，17，颈部 P4 | 128×60×60 |
| 19 | Conv3/s2，18 | 128×30×30 |
| 20 | Concat(19,9) | 384×30×30 |
| 21 | C2f×1，20，颈部 P5 | 256×30×30 |
| 22 | RST，15，P3 专用检测支路 | 64×120×120 |
| 23 | RST，18，P4 专用检测支路 | 128×60×60 |
| 24 | Detect(22,23,21) | `boxes[B,64,18900], scores[B,1,18900]` |

RST 把 BCHW 转 BHWC，两个 pre-LN Swin block 串联后加模块外残差。第一块窗口 5×5，无 shift，第二块 shift=2。P3/P4 窗口数分别为 `576B/144B`，token 数 25，head 数为 2/4，head_dim=32。Q/K/V 为 `[窗口数,heads,25,32]`，点积 logits 加 `[heads,25,25]` 相对位置偏置，结合卷回边界和有效 key mask 后做 FP32 softmax，再回 value dtype。MLP 为 `C→4C→C` 加 GELU，两个子层各有残差。动态输入会 pad 到 5 的倍数，注意力后裁剪，窗口不足时实际 shift 归零。RST 作用在颈部形成之后，PAN 自底向上的计算沿层 15 和 18，RST 输出直接馈入 Detect。[RST YAML](yolov8n-rst.yaml) · [RST 实现](rst.py)

Detect 的 legacy 两路各尺度走两个 3×3 Conv 和一个 1×1。box 和 cls 隐宽均 64，raw 每位置 64 个回归 logits 与 1 个分类 logit，无独立 objectness。总位置 `120²+60²+30²=18,900`，按 P3/P4/P5 展平。每边 16 个 bin，分别 softmax 后取期望 `d=Σ_{i=0}^{15}i·softmax(z)_i`。由 `(grid+0.5)` 的 anchor 和 l/t/r/b 解出框并乘 stride。推理输出 `[B,5,18900]` 的 xywh 与 sigmoid 类分数，NMS 后得到逐图框。

训练用 `batch_idx,cls,bboxes` 从最终增强后的归一化 xywh 转像素 xyxy。TAL 在框内候选中按 `p^.5·max(CIoU,0)^6` 选择至多 10 个点。当前 fork 的 `stal_mode=fixed` 将小于最低 stride 8 的候选框轴长替换为 16，仅用于候选掩码。冲突点按候选最高 overlap 决定归属。软分数用每 GT 最大 alignment 和 overlap 因子归一化。分类 BCE 对全位置求和除以 `S=max(Σtarget_scores,1)`。box 为前景的 `Σtarget_score·(1−CIoU)/S`。DFL 对每边目标距离用 0–14.99 截断后按相邻 bins 线性加权交叉熵，四边平均后以 target score 加权。TAL 取 detached 分数和框；前景空时框和 DFL 项为零。基线权重为 **box=7.5、cls=.5、dfl=0.0**，DFL 投影仍参与 CIoU 反传和推理解码。criterion 返回乘 B 的向量和 detached 日志项，trainer sum 后反传。历史 9 组成对结果 RST 的平均 mAP50–95=.7116、AP50=.9838、P=.9719、R=.9667。该历史 Recall 对應历史验证选择的工作点。[检测头](../ultralytics/nn/modules/head.py#L97) · [损失](../ultralytics/utils/loss.py#L345) · [TAL](../ultralytics/utils/tal.py#L181) · [实训配置](../rst_yolov8n/runs/rst_yolov8n_split42_train2026/args.yaml) · [历史报告](../rst_yolov8n/YOLOv8n与RST测试结果对比.md)

### 2.3 密集漏检发生在哪一步

使用 RST split42/train2026 的 `best.pt` 在 RTX 4060 Laptop 上运行，960×960 letterbox、batch=1、FP32、置信度 `>.25`、NMS IoU=.70、max_det=300。对每一阶段的框用最大基数一对一匹配，门槛 IoU≥.50，次目标为最大总 IoU。四组分别在对应 GT 子集独立匹配，组间计数可能重叠，置信度门槛是本次诊断设定。

| 组 | 图 / GT | 所有解码框覆盖 | 分数>.05 覆盖 | 分数>.25，NMS 前 | NMS 后 | 最终漏检率 |
|---|---:|---:|---:|---:|---:|---:|
| 全量 | 556 / 799 | 799 | 793 | 784 | 782 | 2.13% |
| 密集图内所有 GT | 70 / 193 | 193 | 192 | 187 | 186 | 3.63% |
| 相邻实例 | 28 / 57 | 57 | 57 | 55 | 54 | 5.26% |
| 单目标图 | 328 / 328 | 328 | 324 | 323 | 323 | 1.52% |

密集组的 7 次匹配损失中，6 次发生在置信度筛选，1 次发生在 NMS 后。把分数门槛降为 .05 时，密集组 NMS 前的匹配数从 187 到 192，这是只看候选覆盖的上界。调低置信度带来的误检与最终召回还需同时评估。这个单组诊断支持优先改进分类信号，也足以说明需要把“验证集调低置信度”和“仅改 NMS”纳入对照。[诊断数据](center_baseline_audit.json) · [脚本](audit_center_misses.py)

## 3. 迁移可行性

| 维度 | OCDet 原任务 | 林麝观察与工程映射 |
|---|---|---|
| 目标尺寸 | COCO 80 类与 person，输入 320，S 原生 stride 4；报告 S 的小/中/大 CAS=.193/.652/.889，属于中心点分尺度评价 | 960 输入长边≥64 占 83.82%，两边<32 仅 .26%。P3 保留 120×120 中心图，代表性近邻数据优先验证 s8 |
| 密度 | 同类峰从逐类图独立提取，遮挡和同中心在论文的失败案例中出现。本地 OCDet 目录无完整 COCO 标注，跨域近邻率需用相同尺寸、相同单位另算 | 78 对 GT 满足邻近，只有 1 对 s8 相距≤1 格，0 对同格。理想目标图上 3×3 抑制可能影响 1/78，接近重合时仍需独立匹配和压力集验证 |
| 分布 | 通用自然图像的多类共现，跨类别相交可落入独立通道 | 林麝单类，53.73% 的同帧目标对来自日间样本（396/737）。相邻对主要来自白天室外和夜晚室内，分别为 38/78、20/78。部署评价按 camera/clip 取样 |
| 成像 | 默认 ImageNet 归一化的 RGB，评测以图像数据集为主 | 夜晚室内低显著性达 77.30%，夜晚室外 57.18%。保留 YOLO 归一化和既有成像流程，按曝光/相机分层做等误检率比较 |
| 任务 | 逐类中心坐标与 CAS | 继续预测框和类别。共享 P3 分类特征让中心损失直接更新置信度相关的表征。框错位仍通过 CIoU 与候选覆盖定位 |

在两个同类框有重叠且中心可分辨的条件下，按框几何生成软目标、用 max 合并，同时将各量化中心独立钉到 1，可给共享 P3 特征提供两处明确梯度。对比当前 TAL，中心监督可为一个置信度偏低、分配质量不高的实例提供显式正梯度。低对比、遮挡后几何中心位于背景，以及不同目标量化为同一点，仍会限制热图。把 3×3 原生热图最大池化用于 s8 会覆盖 ±8 输入像素，跨度与 OCDet 上采样后 7×7 的 ±3 像素不同。

| 风险 | 规避与诊断 |
|---|---|
| 大框中心强响应淹没小框，或可见区域与几何中心错开 | 各 GT 中心钉到 1、限制非中心肩部、面积无关归一化、小中心权重 2。按低对比、截断、遮挡组监控配对 TP |
| 共享特征的多任务梯度影响框和单目标分数 | 热图只挂 P3 分类中间特征，首轮从 .10 的损失系数开始，保留原框损失和初始化。记录辅助/原分类在共享层的梯度范数比，发现持续 >.30 时先试 .05 |
| P3 极近目标峰碰撞、同格无法表示两个实例 | 压力集先做同格率与双检率分析。若同格或单格邻域损失占该组基线漏检 ≥20%，启用 P2 消融。GT 几何和预测中心分别记录 |
| 分数排序或 NMS 成为瓶颈 | 记录 raw、置信度前后和 NMS 后的匹配链；利用等 FP/图对照决定是否上线峰值辅助候选恢复 |
| 架构、导出与延迟 | 默认部署把训练分支折除，保持标准 RST state_dict 和 I/O。保留峰值的变体单独跑目标引擎与后处理 P50/P95 门槛 |

## 4. 实现设计

### 4.1 首选结构与小目标变体

```mermaid
flowchart LR
    P3["层 22 · P3 RST"] --> C["P3 分类共享特征"]
    P3 --> R["P3 框回归"]
    C --> S["P3 分类分数"]
    S --> D["三尺度框解码与 NMS"]
    R --> D
    P45["层 23 和 21 · P4/P5"] --> D
    C --> M["中心热图头"]
    P2["层 2 · 可选 P2 细节"] -.-> M
    M --> H["中心损失 · 训练"]
```

首选使用 **P3 分类特征共享、训练期中心监督**。原 `cv3[0]` 分解为 `t=cv3[0][1](cv3[0][0](X22))`、`score3=cv3[0][2](t)`。复用 `t[B,64,H/8,W/8]`，首选中心头只加 `1×1 Conv 64→16 + BN + SiLU → 3×3 DW 16→16/s1/p1 + BN + SiLU → 1×1 Conv 16→1`，得 `center_logits[B,1,H/8,W/8]`。检测 scores 沿已有空间展平维拼接，训练字典增加独立键 `center_logits`。这样用于框推理的检测合同仍输出 `[B,5,18900]`，且辅助梯度直接进入原分类层的前两块。辅助末层 weight 用 `Normal(0,.01)`，bias=`log(.01/.99)`。新增卷积约 1,184 权重 MAC/热图像素，在 960 输入约 17.05M MAC，不含 BN/激活。正式导出的标准 RST 前向没有辅助计算。

当 P3 的漏检归因支持使用更高分辨率时，启用 P2 变体。P3 的 `t` 经 1×1 Conv-BN-SiLU 64→8，在低分辨率按 `size=F2.shape[-2:]` 双线性上采样，`align_corners=False`。层 2 的 `F2[B,32,H/4,W/4]` 用 1×1 Conv-BN-SiLU 32→8。两路按 **通道轴 dim=1** 拼接，顺序 P2、P3，得到 `[B,16,H/4,W/4]`，再用相同的 DW16 和 16→1 输出层，最终 `[B,1,H/4,W/4]`。960 时 P3/P2 热图分别为 120×120/240×240，640 时为 80×80/160×160。P2 变体同样从 P3 分类中间层接回梯度。P2 只提供辅助分支输入，`Detect.nl`、anchors、三个检测 stride 由实际 box 特征确定。

### 4.2 在线标签及小目标峰值

从增强完成的 `batch` 读取 `bboxes[N,4],batch_idx[N],cls[N]`，使用 `batch['img']` 此步的实际 H、W。适用 Mosaic、翻转、缩放、裁剪和矩形输入。在 `no_grad` FP32 下把归一化 xywh 转为浮点输入像素的 `xyxy`，裁剪到 `[0,W]×[0,H]`，有限值、单类 ID 0 和正面积检查。记录过滤数量。网格采样点为 `((u+.5)s,(v+.5)s)`。量化中心为 `u=floor(cx/s),v=floor(cy/s)`，再 clamp。标签原生分辨率生成，padding 属于背景。

1. 常规框先在 box inside 的格点算 GC `η=φ=.5`，分母下限 1e-6，以该框内采样值做 min-max，极差≤1e-6 时允许背景肩部为零。非中心肩部乘上限系数，即 `y_i=min(GC_norm,.85)`。每个正面积框最终强制本框中心格为 1，确保亚格框、边缘框和偶数尺寸中心的训练信号。
2. 小目标为 `w<32 且 h<32`，或者短边小于 `2s`。用单中心截断二维高斯替代该框的 GC 肩部。度量在热图像素上，`r0=clip(floor(min(w,h)/(2s)),1,3)`。找同图最近的其他中心格的 L∞ 距离 `d`，无邻居时 `d=∞`。令 `r=min(r0,max(0,floor((d−1)/2)))`，r 范围 0–3。窗口为 `[−r,r]^2`，`σ=max(.5,(2r+1)/6)`，`y_i=exp(−(dx²+dy²)/(2σ²))`。半径 0 只有中心格。s8 半径 1–3 对应 8–24 像素，s4 对应 4–12 像素。裁剪图外区域并保留中心 1。
3. 全部框以 `amax` 合成 `Y[B,1,H/s,W/s]`。用同样的 `amax` 构造中心权重 `W_peak`，小目标中心权重 2，其他为 1。一个格只监督一次，记录同格实例数和近邻距离直方图。空图令 Y=0、W_peak=1。首轮用按实例的有界 ROI 和 torch GPU `scatter_reduce_(reduce="amax",include_self=True)`。ROI 按块生成，避免 `[N,H/s,W/s]` 大分配，CPU 参考实现对拍。

### 4.3 损失与回传

沿用 `v8DetectionLoss` 的三项归一化与 batch 口径。对中心项，使用 §1.3 的 BCFL 元素公式，设 `α=.90, γ=2`。分类与中心标签的稀疏度和归一化方式不同，林麝参数从以下代码定义开始。

```text
ell = BCFL_element(center_logits.float(), Y, alpha=0.90, gamma=2)
a   = Y * W_peak
b   = 1 - Y
Lcenter_img = sum(a*ell) / max(sum(a),1) + 16*sum(b*ell) / max(sum(b),1)
Lcenter = mean(Lcenter_img over B)
Ltotal = B * (7.5 * LCIoU + 0.5 * LBCE + 0.0 * LDFL + λc * Lcenter)
```

空图的中心项保留背景梯度。16 为初始背景平均项系数，负样本仍全部参与；可在训练集统计 `Y>.6` 像素率，超参只在验证集选择。前 5 个 epoch 的 `λc=.10·min(1,(epoch+1)/5)`，随后 .10，原生比较组取 0。验证用固定 .10 统计 `center_loss`，mAP 的模型选择按第 5 节。标注与梯度无关，原 TAL 的 detach 边界照用。一次前向算 `boxes/scores/center_logits`，先算原生损失，再算热图并把 `BλcLcenter` 追加为第 4 元，日志同步追加 `(λcLcenter).detach()`。trainer 用既有 AMP 梯度缩放、loss.sum()、反传和优化。中心梯度只走热图投影、P3 分类共享层、层 22 RST 与其上游，在 P2 模式也直接进入层 2。R3–R5 框分布输出层由原生检测损失更新。避免第二次 detector forward。

### 4.4 代码修改位置与执行顺序

| 步骤 | 文件与代码合同 | 现场检查 |
|---|---|---|
| 1 | `rst_yolov8n_ocdet/center_head.py` 实现 `CenterDetect(Detect)`。父类按前三个输入通道构造，单类、legacy、reg_max=16、end2end=False。复用 P3 分类特征，训练与验证时追加 `center_logits`，普通推理绕过热图计算。P2 模式使用额外的第四路 P2 特征 | 初始化 stride 探测只读取三路检测特征。原检测输出张量和后处理合同保持一致 |
| 2 | `rst_yolov8n_ocdet/yolov8n-rst-center-p3.yaml`、`yolov8n-rst-center-p2.yaml` 复用当前 RST 的 0–23 层。24 层分别为 `[[22,23,21],1,CenterDetect,[nc,8]]` 和 `[[22,23,21,2],1,CenterDetect,[nc,4]]`。独立包的 `install_center_detect()` 仅在解析自定义配置时临时把 `tasks.Detect` 绑定到其子类，再恢复原类 | P2 模型的 `model.save` 包含层 2；P3/P4/P5 stride 保持 [8,16,32] |
| 3 | `rst_yolov8n_ocdet/center_loss.py` 实现在线标签和 `RSTCenterLoss(v8DetectionLoss)`。原生 YOLO 三项损失完成后再追加中心损失 | 标签使用最终增强后的 `batch_idx,cls,bboxes`，支持空标注 |
| 4 | `rst_yolov8n_ocdet/center_model.py` 提供中心损失 criterion。`rst_yolov8n_ocdet/train_center.py` 使用同层结构且不含热图头的 RST checkpoint，逐项核验所有已有 tensor，只允许热图头新增参数。沿用已有训练超参，中心损失在五个 epoch 内由 .02 升至 .10。自定义 validator 仅在训练验证期间启用热图 | 训练与验证记录第 4 项 loss。实际 AMP/DDP 长训需在目标环境执行确认 |
| 5 | `rst_yolov8n_ocdet/export_center.py` 把检测 tensor 逐键复制到原有 RST YAML，检查缺失和意外 key，再用 256×256 输入比较剥离前后的检测 tensor 后保存标准 RST checkpoint | 导出的推理模型不计算辅助热图 |
| 6 | `rst_yolov8n_ocdet/audit_center_misses.py` 输出原始框、置信度筛选后和 NMS 后的目标覆盖。分组 mAP、MR 与 bootstrap 继续使用 §5 的冻结评估流程 | 对比固定 seed、置信度、NMS 阈值和数据清单 |

首轮热启动 A/B 都从同一个 RST checkpoint 同预算继续训练，例如 split42/seed88 先跑 20 epoch，`imgsz=960,batch=8,AdamW,lr0=5e-5,lrf=.01,weight_decay=.001,warmup_epochs=5,cos_lr=True,amp=True`。mosaic/关闭轮次、随机 seed、采样表、增强和各原生损失系数成对锁定。正式 3×3 组复用每个 split 和训练 seed 的相同初始 RST checkpoint。

### 4.5 有条件保留峰值的推理变体

只有 §5 的训练分支收益不足且候选审计显示仍有阈值或 NMS 恢复空间时，评估峰值辅助。输出额外的原生热图 tensor，后处理按下列合同。首轮仅对 P3 方案执行。

1. 在设备端 sigmoid，mask letterbox padding，筛 `p>.45`。先以 3×3 maxpool 取候选，稳定按概率降序、索引升序排列，保留最多 32 个。全常数图视为无峰，图像边界保留。中心解码为 `((u+.5)s,(v+.5)s)`，始终与 bbox 处在同一 letterbox 坐标系。若压力集出现相邻弱真峰丢失，另行验证移除 maxpool 或 s4 的分支。
2. 先按当前工作点运行基线 NMS。用保留框依分数从高到低优先占用峰，规则为峰在框内且到框中心的欧氏距离 `≤clip(.25·min(w,h),s,3s)`，多个峰取最近、同距离取高分，每框至多占一个峰。对每个未占用峰，从 `q>.05` 的原检测候选中取原始分数前 300 个，按同样空间约束，选 `q·p` 最大且未被使用的候选。最多补 4 个/图，保留条件为 `p≥.60` 且输出分数 `sqrt(qp)` 通过当前工作点（首轮 >.25）。已使用候选不重复。补框与已保留及已补框的 IoU 最大值必须 <.85。若候选与已有框 IoU≥.70，要求该已有框有已关联峰且两峰 L∞≥2 格。最终按分数截断 `max_det=300`。无可用峰直接返回常规 NMS。仅添加已有解码框，坐标恢复使用现有 `scale_boxes`。
3. 向量化比较矩阵上限 `32×300`，峰值和候选匹配均在设备端。该路径纳入导出后处理的 P95。恢复收益应按候选归因、阈值空跑对照和误检分解单独证明。

## 5. 对照、验收和交付

### 5.1 实验与数据

1. 固定 A 为相同初始化/相同预算续训的 RST，另存历史 checkpoint 指标。对照 A1 为仅校准阈值，并用 NMS IoU {.60,.70,.80} 做 A2。B 为 P3 热图训练、标准 RST 推理。C 为 P2 热图训练、标准 RST 推理。D 为 B 带辅助峰值的候选恢复。B 内比较纯 GC 和 GC+小目标高斯，先验证 B 对 A，再逐项打开 C、D。调参使用 val，测试集仅运行冻结配置。
2. 每个候选在 val 上扫描置信度网格 `0.05,0.075,…,0.60`，选择在 `FP/图≤A(.25)+.01` 下密集 recall 最大的阈值，平分选较高门槛。峰值变体先冻结策略参数再校准全局置信度。同步发布固定 `.25` 口径和等误检预算口径。PR 曲线及 AP 基于原生 validator 标准流程。
3. 按 `camera_id,clip_id` 分组检查跨 train/val/test 的泄漏，重复图用内容哈希核查。历史 split 之间重复帧只用于分组复算，不能充作独立样本。发布干预测试集按新摄像头时间块冻结，至少 200 个含密集目标的独立 clip、800 个密集 GT、300 个相邻 GT、300 个单目标 GT。当置信区间达不到门槛时继续收样，覆盖夜室内、夜室外、栏杆、遮挡和远距。连续帧及同一动物同一事件按 clip 做聚类。
4. 压力集单列 `IoU≥.35`、中心距 `<8/8–16/16–32/≥32`、小目标两边<32、ΔE<10、边缘/截断；可用真实远距帧和单独记录的下采样压力样本。0 样本写 N/A，禁止以重复复制提高样本量。输出每个分组的图数、GT 数、TP/FP/FN 和配对变化。夜间及相邻样本人工复核可见实例和漏标。
5. 对密集/相邻/单只，统一先在整图以同类、IoU≥.50 做最大基数、次级最大 IoU 的一对一匹配，再按对应 GT 取 TP/FN。对 FP 按所在图组计数。诊断脚本的子集匹配用于归因，避免由其他 GT 竞争候选造成归因混淆。同行验证再报官方 AP50、AP50–95，以 clip 分层做 2,000 次配对 bootstrap，抽样种子 42 并记录 95% CI。对相邻对补报双检率，定义为同一图 GT 对的两个成员各被不同预测匹配的比例。

### 5.2 上线门槛

下列幅度是效应假设和验收值。当前单组密集 MR=7/193=3.63%，下降 20–35% 相对值对应 0.73–1.27 个百分点，约少 2 次漏检，此样本可诊断但无法单独证明收益。

| 指标 | 预期幅度 | 通过条件 |
|---|---|---|
| 密集漏检率 `MR=FN/(TP+FN)` | 相对下降 20–35% | 等误检预算下 `(MR_A−MR_B)/MR_A≥20%`，且 `MR_A−MR_B` 的配对 95% CI 下界 >0 |
| 相邻漏检与双检 | 相对漏检下降 15–30% | 相邻实例 MR 相对下降 ≥15%，双检率点估计改善，95% CI 下界 ≥−0.5 pp |
| 单只目标 | AP50–95 与固定工作点 Precision 各 −0.3 至 +0.5 pp | 单只 AP50–95、Precision 各差值≥−0.5 pp，单只 Recall ≥−0.5 pp；基线对照的单只 AP50–95 差值 95% CI 下界 ≥−1.0 pp |
| 整体及夜间 | 整体 AP50–95 ≥−0.3 pp | 整体 AP50–95 和两个夜间分层的 Recall 各 ≥−0.5 pp。全量 FP/图 ≤A+.01，同时报告负样本误报率 |
| 真实小目标分组 | 关注 Recall 和中心命中率 | 在含 ≥100 个独立小目标实例的压力集中，Recall 点估计 ≥A；样本未达标时保留小目标上市结论待测 |
| 单帧延迟和吞吐 | 训练辅助折除的结构开销为 0；实测允许评分变化影响 NMS 耗时 | 同设备同后端 batch=1，覆盖预处理、数据传输、推理到最终框，P50/P95 分别满足 `t新/t基≤1.10`，同时报告 `FPS新/FPS基≥0.90`。若基线 MR 为 0，密集改进判定需追加有基线漏检的验证样本 |

测速使用正式部署的输入尺寸、精度、驱动、时钟/功耗模式和解码方式。预加载代表性输入并锁定解码边界，至少 100 帧热身、1,000 帧计时，A/B 交替重复 3 次，显式设备同步，输出 P50/P95 和配对区间。另分报前向和 NMS，夜间、密集组分别测尾延迟。发布交付附部署环境的日志和版本。全量框精度、密集收益和延迟三项一起通过后才替换现有模型。

### 5.3 本次复现命令

在仓库根目录执行，依赖 torch、OpenCV、NumPy、Pillow、SciPy 及本地 Ultralytics。

```powershell
$rebased = 'D:/program/RST/rst_test_evaluation_20261204/rebased'
python rst_yolov8n_ocdet/audit_center_scene.py "$rebased/seed_42/test.txt" "$rebased/seed_88/test.txt" "$rebased/seed_123/test.txt" --output rst_yolov8n_ocdet/center_scene_audit.json
python rst_yolov8n_ocdet/audit_center_misses.py "$rebased/seed_42/test.txt" rst_yolov8n/runs/rst_yolov8n_split42_train2026/weights/best.pt --output rst_yolov8n_ocdet/center_baseline_audit.json
```

图像统计以严格标注读取模式复跑，JSON 字节校验一致。两份审计脚本通过 Python 编译检查。官方峰值与 BCFL 函数通过合成样本检查，覆盖边缘保留、距离等于 3 时低峰被局部最大值筛除、分数等于 .5 的阈值边界、全常数图、损失值和正负梯度方向。当前阶段验证了原 RST 960 输入逐层形状与一个 checkpoint 的基线漏检链。候选模型的训练结果、导出一致性及目标设备延迟仍待实现后验收。
