# 两阶段方案相关论文整理

本文档用于整理当前项目最值得参考的论文，重点服务于以下任务设计：

- Stage 1: `CT + finding 文本 -> 粗定位 / proposal`
- Stage 2: `ROI CT patch -> 精细分割`

表格中的"能不能直接复现"不是指论文是否有代码，而是指：

- 能不能比较直接地拿来作为我们当前项目的起点
- 还是只能作为思路参考

---

## 论文清单

| 论文 | 可借鉴模块 | 对应你们哪一阶段 | 能不能直接复现 | 推荐优先级 |
|---|---|---|---|---|
| ReXGroundingCT: A 3D Chest CT Dataset for Segmentation of Findings from Free-Text Reports | 任务定义, finding-text 到 3D 空间标注的组织方式, benchmark 设定, evaluation 理解 | Stage 1 为主, 也影响整体系统定义 | 不是模型论文, 不能直接复现成系统, 但必须作为任务定义参考 | 高 |
| VoxTell: Free-Text Promptable Universal 3D Medical Image Segmentation | 文本与 3D 体数据融合, free-text prompt 输入, `CT + text -> 3D mask` 基线, 可作为 coarse localizer 或 proposal generator | Stage 1 | 可以较直接作为 Stage 1 baseline, 但需要后处理把 mask 变成 proposal | 最高 |
| ConTEXTual Net 3D: Vision-Language Modeling in PET/CT for Visual Grounding of Positive Findings | 3D 医学 visual grounding 思路, 文本条件注入, finding-level 定位 | Stage 1 | 不太适合直接复现到当前项目, 更适合作为结构参考 | 高 |
| Visual Grounding of Whole Radiology Reports for 3D CT Images | 3D CT 报告 grounding 思想, 解剖先验, 文本到空间区域映射思路 | Stage 1 | 更偏研究参考, 不适合直接当工程起点 | 中高 |
| MedLSAM: Localize and Segment Anything Model for 3D CT Images | 明确的两阶段结构, 先 localization 再 segmentation, proposal 到精修的级联思想 | Stage 1 和 Stage 2 之间的衔接 | 不能直接解决 free-text finding grounding, 但非常适合作系统设计参考 | 高 |
| CNN-based Hierarchical Coarse-to-Fine Segmentation of Pelvic CT Images for Prostate Cancer Radiotherapy | coarse-to-fine 级联, ROI localization map, 从粗定位结果裁 ROI 再做精分割 | Stage 1 到 Stage 2 的衔接 | 可借鉴流程, 但任务域不同, 需要较多改造 | 高 |
| nnDetection: A Self-configuring Method for Medical Object Detection | 3D 医学检测基座, box 表示, detection 训练范式, 如果后续坚持 box-first 可作为主干 | Stage 1 | 可以作为 box-first 路线的工程起点, 但没有 prompt conditioning | 高 |
| Retina U-Net: Embarrassingly Simple Exploitation of Segmentation Supervision for Medical Object Detection | 用 segmentation supervision 帮 detection, box 和 mask 联合思路, 小数据医学检测启发 | Stage 1 | 不适合直接照搬, 但非常值得借鉴监督设计 | 中高 |

---

## 逐篇说明

### 1. ReXGroundingCT

作用：

- 它最重要的价值不是模型，而是告诉我们任务本身应该怎么定义。
- 你们现在做的不是普通病灶检测，也不是普通分割，而是 free-text finding grounding。

最值得借鉴的地方：

- `1 个 CT + 1 条 finding` 作为基本输入单位
- finding-level 标注和 component-level 标注之间的关系
- 为什么文本条件是核心，而不是附加信息

对项目的意义：

- 它帮助你们决定 Stage 1 到底该优化什么
- 也帮助你们解释为什么二阶段可以不再使用 prompt

---

### 2. VoxTell

作用：

- 这是当前最接近你们 Stage 1 目标的现成模型方向。
- 它支持 free-text prompt，输入 3D 医学图像，输出 3D mask。

最值得借鉴的地方：

- 把文本和 3D 体数据联合建模
- 用 free-text 做 prompt-conditioned localization
- 允许输出多处相关区域，而不是强迫成一个单框

对项目的意义：

- 可以直接作为 Stage 1 baseline
- 但不应把原始 mask 直接当最终答案
- 更合理的是把它变成：
  - coarse mask
  - component-wise boxes
  - expanded ROI proposals

---

### 3. ConTEXTual Net 3D

作用：

- 它说明 3D 医学 visual grounding 这条路是成立的。
- 重点不是普通 segmentation，而是"给定文本描述，去 3D 医学图像中找对应区域"。

最值得借鉴的地方：

- vision-language fusion 的设计思路
- finding-level visual grounding 的建模方式
- 如何把文本真正作为条件输入，而不是后验标签

对项目的意义：

- 更适合作为 Stage 1 结构灵感
- 不太适合作为你们的直接起点，因为它不是 chest CT free-text detector

---

### 4. Visual Grounding of Whole Radiology Reports for 3D CT Images

作用：

- 这是很重要的任务认知参考。
- 它强调在 3D CT 上做 report grounding 本身就是一个独立问题。

最值得借鉴的地方：

- 解剖信息在 grounding 里的作用
- 文本结构化之后如何帮助空间定位
- grounding 不等于普通分类或普通分割

对项目的意义：

- 帮你们建立对 Stage 1 的研究视角
- 但工程上不一定能直接拿来复现

---

### 5. MedLSAM

作用：

- 这是一个很像你们整体系统形态的参考。
- 它的核心是：
  - 先 localization
  - 再 segmentation

最值得借鉴的地方：

- 为什么 localization 和 segmentation 要拆成两个步骤
- 为什么第一阶段不需要最终精确
- 如何让第二阶段只在 ROI 内做高质量处理

对项目的意义：

- 非常适合指导你们的系统结构设计
- 尤其适合解释：
  - Stage 1 负责 proposal
  - Stage 2 负责 refinement

限制：

- 它不是 free-text finding grounding
- 更偏 anatomy localization

---

### 6. CNN-based Hierarchical Coarse-to-Fine Segmentation of Pelvic CT Images

作用：

- 这篇很适合参考两阶段级联怎么落地。
- 尽管任务是盆腔器官分割，但 coarse-to-fine 逻辑很有借鉴价值。

最值得借鉴的地方：

- 先生成 ROI localization map
- 再基于 ROI 做更精细的二阶段分割
- 通过缩小搜索空间提升二阶段效果

对项目的意义：

- 你们可以参考它来解释：
  - 为什么 Stage 1 不必太精细
  - 为什么只要把 ROI 给对，Stage 2 就能接得很好

---

### 7. nnDetection

作用：

- 如果以后你们决定一定要做真正的 `prompt -> 3D boxes`，它是很值得考虑的基座。

最值得借鉴的地方：

- 3D box detection 的标准工程范式
- 医学影像中的 detection pipeline
- proposal / box / score 这些检测输出的组织方式

对项目的意义：

- 它不直接解决 prompt conditioning
- 但它可以成为 box-first Stage 1 的 backbone

适用场景：

- 当你们后面想从 `mask -> proposal` 升级到 `text-conditioned detector` 时

---

### 8. Retina U-Net

作用：

- 这篇论文很适合你们，因为你们本来就有 mask 标注。
- 它说明 detection 不一定非要完全丢开 segmentation supervision。

最值得借鉴的地方：

- 用 mask 监督辅助 box 定位
- 在医学数据较少时，充分利用像素级监督
- detection 和 segmentation 的中间形态设计

对项目的意义：

- 很适合启发你们的一阶段监督设计
- 特别适合回答一个问题：
  - 如果最终想输出 proposal / box，能不能仍然利用已有 mask 训练

答案是：

- 可以，而且往往值得这样做

---

## 对你们当前项目的直接建议

如果按当前项目阶段排序，最值得先读的是：

1. VoxTell
2. MedLSAM
3. CNN-based hierarchical coarse-to-fine segmentation
4. ConTEXTual Net 3D
5. nnDetection
6. Retina U-Net
7. Visual Grounding of Whole Radiology Reports for 3D CT Images
8. ReXGroundingCT

这里的排序不是论文质量排序，而是：

- 对你们当前工程推进的帮助大小

### 当前最适合借鉴的系统逻辑

结合这些论文，对你们最合理的当前系统逻辑是：

- `CT + finding 文本`
- `-> Stage 1 prompt-conditioned coarse localization`
- `-> 生成一个或多个 ROI proposals`
- `-> Stage 2 在每个 proposal 上做 fine segmentation`
- `-> 根据 Stage 2 输出决定接受, 丢弃, 或扩框重试`

### 当前最值得落地的思想

1. Stage 1 不要一开始就执着于唯一精确 box
2. Stage 1 的核心是高召回的粗定位
3. VoxTell 可以作为 Stage 1 的 baseline
4. Stage 2 不只是分割器, 也可以是 proposal verifier
5. 如果后续要更强的 box-first 路线, 再考虑 nnDetection 或类似 3D detector 基座

---

## 建议的阅读目的

读这些论文时，建议不要只问：

- "它的结果好不好"

更应该问：

- "它解决的是你们系统里的哪一块"
- "它的输入输出和你们哪一阶段最像"
- "它是可以直接做 baseline, 还是只适合作结构启发"

如果后面继续细化，还可以再拆成两个文档：

- `stage1_related_papers_cn.md`
- `stage2_related_papers_cn.md`

这样会更方便后续写方案和汇报。
