from __future__ import annotations

import csv
import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUT_DOCX = ROOT / "output" / "doc" / "rexgroundingct_two_stage_experiment_report.docx"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fmt(value, digits: int = 4) -> str:
    if value is None:
        return ""
    return f"{float(value):.{digits}f}"


def set_font(run, name: str = "Microsoft YaHei", size: int | None = None, bold: bool | None = None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def set_cell_shading(cell, fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_text(cell, text: str, bold: bool = False, size: int = 9):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if len(text) < 24 else WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(str(text))
    set_font(run, size=size, bold=bold)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def add_table(doc: Document, headers: list[str], rows: list[list[str]], widths: list[float] | None = None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]
        set_cell_text(cell, header, bold=True)
        set_cell_shading(cell, "D9EAF7")
        if widths:
            cell.width = Inches(widths[i])
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            set_cell_text(cells[i], value)
            if widths:
                cells[i].width = Inches(widths[i])
    doc.add_paragraph()
    return table


def add_heading(doc: Document, text: str, level: int = 1):
    p = doc.add_heading(level=level)
    p.paragraph_format.space_before = Pt(8 if level == 1 else 5)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(text)
    set_font(run, name="SimHei", size=15 if level == 1 else 12, bold=True)
    return p


def add_para(doc: Document, text: str, bold_prefix: str | None = None):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(21)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix and text.startswith(bold_prefix):
        run = p.add_run(bold_prefix)
        set_font(run, bold=True)
        run = p.add_run(text[len(bold_prefix):])
        set_font(run)
    else:
        run = p.add_run(text)
        set_font(run)
    return p


def add_bullets(doc: Document, items: list[str]):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.line_spacing = 1.1
        run = p.add_run(item)
        set_font(run)


def add_figure(doc: Document, rel_path: str, caption: str):
    path = ROOT / rel_path
    if not path.exists():
        add_para(doc, f"图像缺失: {rel_path}")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(path), width=Inches(6.65))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(caption)
    set_font(r, size=9)
    r.font.color.rgb = RGBColor(90, 90, 90)


def add_page_number(section):
    footer = section.footer
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = "PAGE"
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr_text)
    run._r.append(fld_char2)


def metric_row(name: str, metric: dict):
    return [
        name,
        fmt(metric["avg_dice"]) if "avg_dice" in metric else "",
        fmt(metric["avg_recall"]) if "avg_recall" in metric else "",
    ]


def build_report():
    selected = load_json(ROOT / "outputs" / "stage2_feedback_selected_subset50_eval.json")
    selected_summary = selected["summary"]
    report_metrics = load_json(ROOT / "outputs" / "report_metrics_subset50.json")
    coverage_eval = load_json(ROOT / "outputs" / "eval_two_stage_pipeline_subset50_fixed_full.json")
    fixed_summary = load_json(ROOT / "outputs" / "two_stage_subset50_fixed_summary.json")
    feedback_rerun = load_json(ROOT / "outputs" / "eval_stage2_feedback_expand_rerun_subset50.json")
    degradation_rows = load_csv(ROOT / "outputs" / "strong_degradation_stage2_analysis.csv")

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)
    add_page_number(section)

    styles = doc.styles
    styles["Normal"].font.name = "Microsoft YaHei"
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    styles["Normal"].font.size = Pt(10.5)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("ReXGroundingCT 两阶段定位与分割系统实验报告")
    set_font(run, name="SimHei", size=20, bold=True)
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("VoxTell Stage 1 proposal + STU-Net Stage 2 refinement + verifier feedback")
    set_font(run, size=11)
    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = meta.add_run("实验版本: subset50_fixed | 输出目录: outputs/ | 报告类型: 验证型实验总结")
    set_font(run, size=10)
    doc.add_paragraph()

    add_heading(doc, "一、摘要", 1)
    add_para(
        doc,
        "本实验验证了一个面向 ReXGroundingCT 的两阶段 CT 病灶 grounding 与 segmentation 原型系统。"
        "系统第一阶段使用 VoxTell 根据 CT 和 finding text 生成 prompt-conditioned coarse mask, 再将 mask 转换为 connected-component proposal ROI。"
        "第二阶段使用已训练的 STU-Net-S 在 proposal ROI 内进行精细分割。"
        "在此基础上，本实验进一步加入 Stage 2 verifier feedback, 对边界接触的大病灶 proposal 进行扩大 ROI rerun, 并在原 Stage 2 和 rerun Stage 2 之间进行选择。"
    )
    add_para(
        doc,
        "在 50 CT, 202 prompts 的验证子集上，Stage 2 相比 Stage 1 提升了 prompt-average Dice 和 Recall。"
        "加入 feedback selection 后，有 Stage 2 结果的 173 prompts 上 Dice 从 0.3189 提升到 0.3264, Recall 从 0.4820 提升到 0.4976。"
        "删去 Stage 1 和原 Stage 2 都全 0 的 73 个 prompt 后，feedback 将 Dice 从 0.4276 提升到 0.4377, Recall 从 0.6464 提升到 0.6673。"
        "这说明 feedback 机制主要作用于已有可用 proposal 的样本，而 Stage 1 完全 miss 的样本仍需通过后续 Stage 1 fine-tune 或 prompt strategy 改善。"
    )

    add_heading(doc, "二、实验目标与系统设计", 1)
    add_para(
        doc,
        "本项目关注的不是单个分割模型的孤立性能，而是验证 CT + finding text 到最终病灶 mask 的系统链路是否成立。"
        "系统设计假设为: Stage 1 负责高召回、prompt-conditioned 粗定位; Stage 2 负责在 ROI 内进行细分割; Stage 2 verifier 负责发现 proposal 是否可能被截断、是否存在过分割或欠分割风险。"
    )
    add_table(
        doc,
        ["模块", "输入", "输出", "作用"],
        [
            ["Stage 1 VoxTell", "CT + finding text", "coarse mask", "根据文本提示进行粗定位"],
            ["Proposal extraction", "Stage 1 mask", "component bbox / expanded ROI", "将 coarse mask 转换为 Stage 2 可用 ROI"],
            ["Stage 2 STU-Net-S", "ROI CT patch", "ROI segmentation mask", "在候选区域内做精细分割"],
            ["Verifier feedback", "Stage 2 mask + verifier signals", "accept / rerun / review decision", "根据 Stage 2 输出反向修正 proposal 使用策略"],
        ],
        widths=[1.4, 1.7, 1.8, 2.5],
    )

    add_heading(doc, "三、数据与实验设置", 1)
    scope = fixed_summary["dataset_scope"]
    proposals = fixed_summary["proposals"]
    stage2_verifier = fixed_summary["stage2_verifier"]
    add_table(
        doc,
        ["项目", "数值"],
        [
            ["CT 数量", str(scope["ct_count"])],
            ["Prompt 数量", str(scope["prompt_count"])],
            ["平均每 CT prompt 数", fmt(scope["avg_prompts_per_ct"], 2)],
            ["Stage 1 非空 mask", f"{fixed_summary['stage1']['nonempty_stage1_masks']} / {scope['prompt_count']}"],
            ["Proposal 聚类前数量", str(proposals["proposal_count_before_dedup"])],
            ["Proposal 聚类后数量", str(proposals["proposal_count_after_clustering"])],
            ["平均每 prompt proposal 数", fmt(proposals["avg_proposals_per_prompt"], 4)],
            ["Stage 2 touches border 数量", str(stage2_verifier["touches_border_count"])],
        ],
        widths=[2.8, 3.2],
    )
    add_para(
        doc,
        "Stage 2 模型使用 outputs/stage2_stunet_full/best.pt。"
        "原始 Stage 2 推理 patch size 为 96 x 96 x 48。"
        "feedback expand-rerun 对 touches_border 的 16 个 proposal 扩大 bbox, 并使用 128 x 128 x 64 patch 重新推理。"
    )

    add_heading(doc, "四、指标定义", 1)
    add_table(
        doc,
        ["指标", "定义", "解释重点"],
        [
            ["Average Dice / Recall", "对每个 prompt 单独计算后取平均", "每个 prompt 权重相同，适合衡量总体 case-level 表现"],
            ["Global Dice", "2 * sum(intersection) / (sum(pred voxels) + sum(GT voxels))", "体素 micro-average, 大病灶权重更高"],
            ["Global HIT Rate", "预测和 GT 有任意体素重叠的 prompt 比例", "主要反映是否命中目标"],
            ["Instance Precision / Recall / F1", "prompt-level instance 口径: 非空预测为一个实例，有重叠为 TP", "主要反映 finding 级命中，不反映 mask 形状质量"],
            ["GT coverage", "proposal 内 GT 体素数 / GT 总体素数", "用于区分 proposal hit 和真正覆盖病灶"],
        ],
        widths=[1.8, 3.0, 2.2],
    )
    add_para(
        doc,
        "需要特别注意，Average Dice 和 Global Dice 可能给出不同趋势。"
        "Average Dice 中每个 prompt 权重相同，而 Global Dice 会被大病灶主导。"
        "因此，本报告同时展示两类指标，并分别解释其含义。"
    )

    add_heading(doc, "五、主要结果", 1)
    add_heading(doc, "5.1 Prompt-average Dice 与 Recall", 2)
    add_table(
        doc,
        ["评估口径", "方法", "Average Dice", "Average Recall"],
        [
            ["全部 202 prompts", "Stage 1", "0.2507", "0.3584"],
            ["全部 202 prompts", "Original Stage 2", fmt(selected_summary["baseline_original_stage2_all_prompts"]["avg_dice"]), fmt(selected_summary["baseline_original_stage2_all_prompts"]["avg_recall"])],
            ["全部 202 prompts", "Feedback Stage 2", fmt(selected_summary["feedback_selected_all_prompts"]["avg_dice"]), fmt(selected_summary["feedback_selected_all_prompts"]["avg_recall"])],
            ["有 Stage 2 结果的 173 prompts", "Stage 1", "0.2928", "0.4185"],
            ["有 Stage 2 结果的 173 prompts", "Original Stage 2", fmt(selected_summary["baseline_original_stage2_stage2_only"]["avg_dice"]), fmt(selected_summary["baseline_original_stage2_stage2_only"]["avg_recall"])],
            ["有 Stage 2 结果的 173 prompts", "Feedback Stage 2", fmt(selected_summary["feedback_selected_stage2_only"]["avg_dice"]), fmt(selected_summary["feedback_selected_stage2_only"]["avg_recall"])],
            ["删去全 0 后 129 prompts", "Stage 1", "0.3926", "0.5612"],
            ["删去全 0 后 129 prompts", "Original Stage 2", "0.4276", "0.6464"],
            ["删去全 0 后 129 prompts", "Feedback Stage 2", "0.4377", "0.6673"],
        ],
        widths=[2.4, 1.8, 1.2, 1.2],
    )
    add_para(
        doc,
        "从 prompt-average 指标看，Stage 2 在原有 proposal 上带来稳定增益，feedback selection 进一步提升。"
        "在有 Stage 2 结果的 173 prompts 上，feedback 将 Dice 提升 0.0075, Recall 提升 0.0156。"
        "删去 Stage 1 和原 Stage 2 都全 0 的样本后，feedback 的收益更明显，说明其主要作用于 Stage 1 已经提供可用 proposal 的样本。"
    )

    add_heading(doc, "5.2 Global 与 Instance 指标", 2)
    allm = report_metrics["all_202"]
    nzm = report_metrics["exclude_stage1_and_original_stage2_all_zero"]
    def global_rows(block):
        names = [("Stage 1", "stage1"), ("Original Stage 2", "original_stage2"), ("Feedback Stage 2", "feedback")]
        return [
            [
                name,
                fmt(block[key]["global_dice"]),
                fmt(block[key]["global_hit_rate"]),
                fmt(block[key]["instance_precision"]),
                fmt(block[key]["instance_recall"]),
                fmt(block[key]["instance_f1"]),
            ]
            for name, key in names
        ]

    add_table(
        doc,
        ["全部 202 prompts", "Global Dice", "Global HIT Rate", "Inst Precision", "Inst Recall", "Inst F1"],
        global_rows(allm),
        widths=[1.7, 1.1, 1.2, 1.2, 1.1, 1.0],
    )
    add_table(
        doc,
        ["删去全 0 后 129 prompts", "Global Dice", "Global HIT Rate", "Inst Precision", "Inst Recall", "Inst F1"],
        global_rows(nzm),
        widths=[1.7, 1.1, 1.2, 1.2, 1.1, 1.0],
    )
    add_para(
        doc,
        "Global Dice 上 Stage 1 高于 Original Stage 2, 这并不表示 Stage 1 在所有 prompt 上更好。"
        "原因是 Global Dice 按体素加权，大病灶对结果影响极大。"
        "前面的失败分析显示，Original Stage 2 对部分 mass 类大病灶存在欠分割，导致 Global Dice 明显下降。"
        "feedback 通过 expand-rerun 和 selection 修复了一部分大病灶，因此 Global Dice 从 0.2969 提升到 0.3814。"
    )
    add_para(
        doc,
        "Instance 指标变化较小，说明 feedback 主要改善已命中的样本的 mask 质量，而不是显著增加新命中的 prompt。"
        "这也符合系统机制: 如果 Stage 1 完全没有生成可用 proposal, Stage 2 feedback 无法凭空恢复目标。"
    )

    add_heading(doc, "六、Proposal coverage 分析", 1)
    cov_summary = coverage_eval["summary"]
    add_table(
        doc,
        ["指标", "数值"],
        [
            ["Proposal recall", fmt(cov_summary["proposal_recall"])],
            ["Average best proposal GT coverage", fmt(cov_summary["avg_best_proposal_gt_coverage"])],
            ["Average best Stage 2 proposal GT coverage", fmt(cov_summary["avg_best_stage2_proposal_gt_coverage"])],
            ["Hit 但 best coverage < 0.25", str(cov_summary["proposal_hit_but_best_gt_coverage_below"]["0.25"])],
            ["Hit 但 best coverage < 0.50", str(cov_summary["proposal_hit_but_best_gt_coverage_below"]["0.5"])],
            ["Hit 但 best coverage < 0.75", str(cov_summary["proposal_hit_but_best_gt_coverage_below"]["0.75"])],
            ["Hit 但 best coverage < 0.90", str(cov_summary["proposal_hit_but_best_gt_coverage_below"]["0.9"])],
        ],
        widths=[3.6, 2.0],
    )
    add_para(
        doc,
        "Proposal hit 只表示 proposal 与 GT 有交集，并不表示 ROI 完整覆盖病灶。"
        "coverage 分析显示，许多 hit 样本仍然只覆盖了 GT 的一部分。"
        "这解释了为什么部分 hit_but_stage2_poor 样本中 Stage 2 无法恢复完整病灶: Stage 2 只在 ROI 内工作，ROI 外的病灶无法被恢复。"
    )

    add_heading(doc, "七、失败模式分析", 1)
    add_table(
        doc,
        ["失败模式", "现象", "原因判断", "工程含义"],
        [
            ["total_failure", "Stage 1 和 proposal 均未命中 GT", "Stage 1 recall / prompt grounding 失败", "需要 Stage 1 fine-tune 或 prompt/proposal 策略改进"],
            ["hit_but_stage2_poor", "proposal hit 但 Stage 2 Dice 很低", "coverage 不足或选择了错误 proposal", "需要 proposal ranking 和 coverage proxy"],
            ["small nodule degradation", "Stage 1 已较好，Stage 2 把小 mask 分大", "过分割，precision collapse", "不能对小结节无脑采用 Stage 2"],
            ["mass degradation", "proposal 覆盖较好，Stage 2 只分出局部", "欠分割或大 ROI 分布不适配", "适合 verifier-guided expand-rerun"],
            ["multi / patchy", "多灶或片状目标不稳定", "单一 compact ROI 假设较弱", "后续应考虑 top-k merge 或类型化策略"],
        ],
        widths=[1.7, 2.1, 2.2, 2.1],
    )
    overseg = sum(1 for r in degradation_rows if r["failure_kind"] == "stage2_overseg_precision_collapse")
    underseg = sum(1 for r in degradation_rows if r["failure_kind"] == "stage2_underseg_recall_collapse")
    mixed = sum(1 for r in degradation_rows if r["failure_kind"] == "stage2_mixed_shift_or_bad_refine")
    shape = sum(1 for r in degradation_rows if r["failure_kind"] == "stage2_shape_quality_drop")
    add_table(
        doc,
        ["Strong degradation 子类", "数量", "解释"],
        [
            ["Stage 2 overseg precision collapse", str(overseg), "主要集中于小结节，Stage 2 recall 高但 precision 下降"],
            ["Stage 2 underseg recall collapse", str(underseg), "主要集中于 mass, Stage 2 只分到局部"],
            ["Mixed shift or bad refine", str(mixed), "recall 与 precision 均不理想"],
            ["Shape quality drop", str(shape), "形状质量下降但非极端崩坏"],
        ],
        widths=[2.5, 0.8, 3.7],
    )

    add_heading(doc, "八、Stage 2 feedback 实验", 1)
    add_para(
        doc,
        "feedback 机制分为两步。第一步为 policy replay, 根据 Stage 2 verifier 信号标记 possible_overseg_review 和 needs_expand_rerun。"
        "第二步对 needs_expand_rerun 的样本实际扩大 bbox 并使用更大 patch 重新运行 Stage 2。"
        "最后在原 Stage 2 和 rerun Stage 2 之间进行选择。"
    )
    add_table(
        doc,
        ["Feedback 阶段", "结果"],
        [
            ["Policy replay", "accept_stage2: 105; no_stage2: 29; possible_overseg_review: 52; needs_expand_rerun: 16"],
            ["Expand-rerun", f"16 cases; improved: {feedback_rerun['improved_vs_original_stage2']}; worsened: {feedback_rerun['worsened_vs_original_stage2']}; avg Dice delta: {fmt(feedback_rerun['avg_delta_rerun_minus_original_stage2'])}"],
            ["Final selection", f"feedback_rerun selected: {selected_summary['num_feedback_rerun_selected']}; kept original after review: {selected_summary['num_feedback_review_kept_original']}"],
            ["Oracle upper bound", "stage2-only Dice / Recall: 0.3266 / 0.5015, only for analysis, not deployable"],
        ],
        widths=[2.1, 4.8],
    )
    add_para(
        doc,
        "feedback rerun 对 mass 类样本具有实际价值，例如 case_007123 从 0.1766 提升到 0.5904, case_005882 从 0.4026 提升到 0.5558。"
        "但 rerun 也会使部分样本变差，例如 case_000811 从 0.6849 降到 0.5164。"
        "因此，feedback 的关键不是无脑替换，而是保留原 Stage 2 和 rerun Stage 2, 再做 selection。"
    )

    add_heading(doc, "九、代表性可视化", 1)
    add_figure(
        doc,
        "outputs/visualizations/strong_improvement_01_case_004291.png",
        "图 1. Stage 2 strong improvement: proposal coverage 较好时，Stage 2 能显著改善 Stage 1。",
    )
    add_figure(
        doc,
        "outputs/visualizations/strong_degradation_01_case_007801.png",
        "图 2. 小结节 strong degradation: Stage 2 将原本较贴合的小结节 mask 分大，表现为 precision 下降。",
    )
    add_figure(
        doc,
        "outputs/visualizations/strong_degradation_02_case_005882.png",
        "图 3. Mass strong degradation: ROI 覆盖较好，但 Stage 2 只分出局部区域，表现为 recall 下降。",
    )
    add_figure(
        doc,
        "outputs/visualizations/hit_but_stage2_poor_02_case_007529.png",
        "图 4. Hit but Stage 2 poor: proposal hit 不等于完整覆盖，coverage 和 proposal selection 仍然关键。",
    )

    add_heading(doc, "十、讨论", 1)
    add_para(
        doc,
        "当前实验结果支持两阶段系统设计。Stage 1 作为 prompt-conditioned coarse localizer 能够提供候选区域，Stage 2 在许多样本上改善 prompt-average segmentation quality。"
        "与此同时，Stage 2 并不是无条件更好。小结节场景中它可能过分割，大病灶场景中它可能欠分割。"
        "feedback 机制的价值在于让 Stage 2 的输出不再只是最终答案，而是参与下一步决策。"
    )
    add_para(
        doc,
        "从指标角度看，Average Dice/Recall 和 Global Dice 的差异揭示了不同问题。"
        "Average 指标显示 Stage 2 和 feedback 带来稳定增益。"
        "Global Dice 则暴露了 Original Stage 2 在大病灶上损失较大，而 feedback 能部分修复。"
        "Instance 指标变化有限，说明当前 feedback 主要改善已有命中样本的 mask 质量，而不是解决 Stage 1 完全 miss。"
    )

    add_heading(doc, "十一、结论与下一步", 1)
    add_bullets(
        doc,
        [
            "两阶段系统在 50 CT subset 上已经形成可运行闭环，并在 prompt-average Dice/Recall 上优于 Stage 1。",
            "Stage 2 feedback selection 在 173 个有 Stage 2 结果的 prompts 上将 Dice 从 0.3189 提升到 0.3264, Recall 从 0.4820 提升到 0.4976。",
            "删去 Stage 1 和原 Stage 2 都全 0 的样本后，feedback 将 Dice 从 0.4276 提升到 0.4377, Recall 从 0.6464 提升到 0.6673。",
            "Global Dice 显示 Original Stage 2 对大病灶存在明显损失，feedback 将全部 202 prompts 的 Global Dice 从 0.2969 提升到 0.3814。",
            "Stage 1 recall/coverage 仍是主要瓶颈。Stage 1 完全 miss 的样本无法通过 Stage 2 feedback 恢复。",
        ],
    )
    add_para(
        doc,
        "建议下一步优先做两项验证。第一，将当前 feedback 流程扩大到 100 或 200 CT 子集，验证 selection 规则是否稳定。"
        "第二，在 1333 source images 上准备 Stage 1 fine-tune 或更强 prompt strategy, 目标是减少全 0 和低 coverage 样本。"
        "如果更大子集上仍能稳定复现当前趋势，则该系统可以作为验证型项目的主要实验结论。"
    )

    add_heading(doc, "附录: 主要输出文件", 1)
    add_table(
        doc,
        ["文件", "说明"],
        [
            ["outputs/eval_two_stage_pipeline_subset50_fixed_full.json", "基础两阶段评估与 GT coverage"],
            ["outputs/stage2_feedback_policy_subset50/policy_decisions.csv", "Stage 2 feedback policy replay 决策"],
            ["outputs/stage2_feedback_expand_rerun_subset50/stage2_result_manifest.jsonl", "Expand-rerun Stage 2 结果"],
            ["outputs/stage2_feedback_selected_subset50_eval.json", "Feedback selection 后的最终评估"],
            ["outputs/report_metrics_subset50.json", "Global Dice, HIT Rate, Instance 指标"],
            ["outputs/visualizations/visualization_index.csv", "代表性可视化索引"],
        ],
        widths=[3.8, 3.2],
    )

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_DOCX)
    print(OUT_DOCX)


if __name__ == "__main__":
    build_report()
