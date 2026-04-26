from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "doc" / "two_stage_failure_mode_analysis.docx"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def set_cell_shading(cell, fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_text(cell, text: str, bold: bool = False):
    cell.text = ""
    p = cell.paragraphs[0]
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(9)


def add_kv_table(doc: Document, rows: list[tuple[str, str]]):
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    set_cell_text(hdr[0], "项目", True)
    set_cell_text(hdr[1], "数值 / 解释", True)
    set_cell_shading(hdr[0], "D9EAF7")
    set_cell_shading(hdr[1], "D9EAF7")
    for key, value in rows:
        cells = table.add_row().cells
        set_cell_text(cells[0], key)
        set_cell_text(cells[1], value)
    doc.add_paragraph()


def add_table(doc: Document, headers: list[str], body: list[list[str]]):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for idx, header in enumerate(headers):
        set_cell_text(table.rows[0].cells[idx], header, True)
        set_cell_shading(table.rows[0].cells[idx], "D9EAF7")
    for row in body:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            set_cell_text(cells[idx], value)
    doc.add_paragraph()


def add_figure(doc: Document, image_rel: str, caption: str):
    path = ROOT / image_rel
    if not path.exists():
        doc.add_paragraph(f"图缺失: {image_rel}")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(path), width=Inches(6.7))
    cap = doc.add_paragraph(caption)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in cap.runs:
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor(90, 90, 90)


def add_bullets(doc: Document, items: list[str]):
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def fmt(x: float, n: int = 3) -> str:
    return f"{x:.{n}f}"


def build_doc():
    eval_payload = load_json(ROOT / "outputs" / "eval_two_stage_pipeline_subset50_fixed_full.json")
    summary = eval_payload["summary"]
    degr_rows = load_csv(ROOT / "outputs" / "strong_degradation_stage2_analysis.csv")
    vis_rows = load_csv(ROOT / "outputs" / "visualizations" / "visualization_index.csv")

    degradation_counter = Counter(r["failure_kind"] for r in degr_rows)
    lesion_counter = Counter(r["lesion_type"] for r in degr_rows)
    border_counter = Counter(r["touches_border"] for r in degr_rows)

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.65)
    section.right_margin = Inches(0.65)

    styles = doc.styles
    styles["Normal"].font.name = "Microsoft YaHei"
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    styles["Normal"].font.size = Pt(10.5)
    for name in ["Title", "Heading 1", "Heading 2", "Heading 3"]:
        styles[name].font.name = "Microsoft YaHei"
        styles[name]._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("两阶段 ReXGroundingCT 失败模式分析草案")
    run.bold = True
    run.font.size = Pt(18)
    doc.add_paragraph("基于 subset50_fixed 50 CT 实验结果，整理现象分类、原因假设和下一步工程优先级。")
    doc.add_paragraph()

    doc.add_heading("1. 当前结论概览", level=1)
    add_kv_table(
        doc,
        [
            ("数据范围", "50 CT, 202 prompts"),
            ("Stage 1 平均 Dice / Recall", f"{fmt(summary['avg_stage1_dice'])} / {fmt(summary['avg_stage1_recall'])}"),
            ("Proposal recall", fmt(summary["proposal_recall"])),
            ("Best Stage 2 平均 Dice / Recall", f"{fmt(summary['avg_best_stage2_dice'])} / {fmt(summary['avg_best_stage2_recall'])}"),
            ("平均 best proposal GT coverage", fmt(summary["avg_best_proposal_gt_coverage"])),
            ("平均 best Stage 2 proposal GT coverage", fmt(summary["avg_best_stage2_proposal_gt_coverage"])),
        ],
    )

    doc.add_paragraph(
        "核心判断: Stage 1 recall 仍然是系统瓶颈，但不能把所有失败都归因于 Stage 1。"
        "加入 GT coverage 后可以看到两类问题: 一类是 proposal 没有真正覆盖完整病灶，另一类是 proposal 已经覆盖病灶但 Stage 2 refine 变差。"
    )

    doc.add_heading("2. 关键术语", level=1)
    add_kv_table(
        doc,
        [
            ("GT", "Ground Truth, 人工标注的真实病灶区域。"),
            ("proposal", "Stage 1 生成的候选 ROI。Stage 2 只在这个区域内做精细分割。"),
            ("proposal hit", "proposal 和 GT 有任何交集。这个指标很粗，只要碰到一点 GT 就算 hit。"),
            ("GT coverage", "proposal 内包含的 GT 体素数 / GT 总体素数。这个指标衡量 ROI 是否真正包住病灶。"),
            ("over-segmentation", "过分割。模型把不属于病灶的区域也分成病灶，通常表现为 precision 下降。"),
            ("under-segmentation", "欠分割。模型只分出病灶的一部分，通常表现为 recall 下降。"),
            ("touches_border", "Stage 2 mask 碰到 ROI 边界。可能提示 ROI 被截断，或目标过大/贴边。"),
        ],
    )

    doc.add_heading("3. 失败模式分类", level=1)
    add_table(
        doc,
        ["类别", "典型现象", "当前原因判断", "下一步动作"],
        [
            [
                "total_failure",
                "Stage 1 和 proposal 都没有命中 GT。",
                "主要是 Stage 1 prompt-conditioned localization 失败。",
                "优先做 prompt variants 和 lesion-type routing。",
            ],
            [
                "hit_but_stage2_poor",
                "proposal hit 为 True, 但 Stage 2 Dice 很低。",
                "混合问题。很多样本 GT coverage 很低，或系统选中了 coverage 更差的 proposal。",
                "改 proposal ranking, 引入 coverage proxy 和 verifier score。",
            ],
            [
                "strong_degradation: 小结节",
                "Stage 1 已经很好，Stage 2 把小 mask 扩大，Dice 下降。",
                "Stage 2 过分割，recall 不低但 precision collapse。",
                "小结节上增加 Stage 2 accept/reject, 必要时保留 Stage 1。",
            ],
            [
                "strong_degradation: mass",
                "GT coverage 很高，但 Stage 2 只分出大病灶局部。",
                "Stage 2 欠分割或大 ROI 分布不适配，常伴随 touches_border=True。",
                "mass 走 expand-and-rerun 或单独 ROI 策略。",
            ],
            [
                "multi-nodule / patchy",
                "目标分散或形态不规则，单个小 ROI 不稳定。",
                "单 proposal 假设不适合多灶或片状病变。",
                "保留 top-k proposal 并按类型 merge, 不只选一个 best。",
            ],
        ],
    )

    doc.add_heading("4. Strong degradation 的专门分析", level=1)
    doc.add_paragraph(
        "这里把 Stage 2 Dice 比 Stage 1 Dice 下降超过 0.05 的样本定义为有意义退化，共 44 个。"
        "这 44 个样本不是同一种错误。"
    )
    add_table(
        doc,
        ["Stage 2 退化类型", "数量", "解释"],
        [
            ["stage2_overseg_precision_collapse", str(degradation_counter["stage2_overseg_precision_collapse"]), "主要是小结节。Stage 2 recall 高，但 precision 下降，说明多分了假阳性。"],
            ["stage2_shape_quality_drop", str(degradation_counter["stage2_shape_quality_drop"]), "recall/precision 没有极端崩，但形状质量变差。"],
            ["stage2_mixed_shift_or_bad_refine", str(degradation_counter["stage2_mixed_shift_or_bad_refine"]), "recall 和 precision 都不理想，可能是局部错位或 refine 不稳定。"],
            ["stage2_underseg_recall_collapse", str(degradation_counter["stage2_underseg_recall_collapse"]), "主要是大 mass。Stage 2 precision 不低，但只覆盖病灶一部分。"],
        ],
    )
    add_table(
        doc,
        ["病灶类型", "退化样本数", "主要失败形态"],
        [
            ["single_nodule", str(lesion_counter["single_nodule"]), "小目标过分割。Stage 2 预测体积通常比 Stage 1 更大。"],
            ["multi_nodule_or_multi_lesion", str(lesion_counter["multi_nodule_or_multi_lesion"]), "多灶目标选择和合并不稳定，也有过分割。"],
            ["mass", str(lesion_counter["mass"]), "大目标欠分割，Stage 2 只分出局部。"],
            ["patchy_consolidation", str(lesion_counter["patchy_consolidation"]), "形态不规则，单一 ROI/单一组件假设较弱。"],
        ],
    )
    doc.add_paragraph(
        f"退化样本中 touches_border=False 有 {border_counter['False']} 个，touches_border=True 有 {border_counter['True']} 个。"
        "这说明小结节过分割通常不是边界截断导致；mass 类退化则更常见边界/大 ROI 问题。"
    )

    doc.add_heading("5. 代表性图例", level=1)
    add_figure(
        doc,
        "outputs/visualizations/strong_degradation_01_case_007801.png",
        "图 1. 小结节过分割: Stage 1 已经贴合，Stage 2 覆盖 GT 但明显分大，precision 下降。",
    )
    add_figure(
        doc,
        "outputs/visualizations/strong_degradation_02_case_005882.png",
        "图 2. mass 欠分割: proposal 基本覆盖 GT，但 Stage 2 只分出局部区域，recall 下降。",
    )
    add_figure(
        doc,
        "outputs/visualizations/hit_but_stage2_poor_02_case_007529.png",
        "图 3. hit 但 Stage 2 poor: 存在 proposal 命中问题或 proposal 选择问题，hit 不等于 coverage 足够。",
    )
    add_figure(
        doc,
        "outputs/visualizations/strong_improvement_01_case_004291.png",
        "图 4. 正例对照: proposal 覆盖充分时，Stage 2 可以明显改善 Stage 1。",
    )

    doc.add_heading("6. 对原因的当前判断", level=1)
    add_bullets(
        doc,
        [
            "Stage 1 的主要问题是召回和 coverage。proposal hit 只表示碰到 GT, 不能表示 ROI 完整。",
            "hit_but_stage2_poor 中有一部分本质上不是 Stage 2 能力问题，而是 Stage 1 proposal coverage 低或 proposal selection 错。",
            "strong_degradation 大多不是 Stage 1 coverage 问题。很多样本 coverage 超过 0.9, 但 Stage 2 refine 后更差。",
            "小结节 strong_degradation 的主因是 Stage 2 过分割: recall 高，precision 下降。",
            "mass strong_degradation 的主因是 Stage 2 欠分割或大 ROI 不适配: precision 不低，recall 大幅下降。",
            "多发/patchy 类样本不适合只选一个 compact proposal, 后续应考虑 top-k merge 和类型化规则。",
        ],
    )

    doc.add_heading("7. 下一步性价比建议", level=1)
    add_table(
        doc,
        ["优先级", "动作", "为什么性价比高", "风险"],
        [
            [
                "P0",
                "做 lesion-type routing 的规则版分类器",
                "不需要训练模型，只基于 prompt 关键词即可把小结节、mass、多发、patchy 分开。",
                "规则粗糙，但足够支撑第一版策略分流。",
            ],
            [
                "P0",
                "做 Stage 2 accept/reject 规则",
                "直接针对 strong_degradation: 小结节过分割时保留 Stage 1, mass 欠分割时触发 rerun。",
                "需要设计无 GT 的 proxy, 先在 subset50 上回放验证。",
            ],
            [
                "P1",
                "proposal ranking 加 verifier score",
                "解决 hit_but_stage2_poor 中选错 proposal 的问题。",
                "不同 lesion type 的 verifier 权重不同，不能一套规则通用。",
            ],
            [
                "P1",
                "mass / patchy expand-and-rerun",
                "针对 touches_border 和大目标欠分割。",
                "计算量增加，小结节不应默认扩大。",
            ],
            [
                "P2",
                "重新训练或微调 Stage 2",
                "可能从根上改善推理 ROI 分布不匹配。",
                "成本高，且需要先明确训练样本该怎么构造。",
            ],
        ],
    )

    doc.add_paragraph(
        "建议先做 P0: 规则版 lesion-type routing + Stage 2 accept/reject。"
        "原因是这两项不需要重跑大模型训练，也不改变 Stage 1/Stage 2 主干，能快速验证是否可以减少 strong_degradation。"
    )

    doc.add_heading("8. 建议讨论问题", level=1)
    add_bullets(
        doc,
        [
            "小结节场景下，是否允许最终结果保留 Stage 1 而不是强制使用 Stage 2?",
            "mass 场景下，expand-and-rerun 的触发条件用 touches_border, foreground_ratio, 还是二者组合?",
            "多发结节是否应该输出 top-k proposals 的合并结果，而不是一个 best proposal?",
            "下一轮实验的目标指标是平均 Dice 提升，还是先减少 strong_degradation 数量?",
        ],
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build_doc()
