from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_mask(path: Path) -> np.ndarray:
    return np.asarray(nib.load(str(path)).dataobj) > 0


def load_mask_roi(path: Path, bbox: list[int]) -> np.ndarray:
    img = nib.load(str(path))
    x1, y1, z1, x2, y2, z2 = bbox
    return np.asarray(img.dataobj[x1:x2, y1:y2, z1:z2]) > 0


def metrics(pred: np.ndarray, gt_roi: np.ndarray, gt_total: int) -> dict:
    inter = int(np.logical_and(pred, gt_roi).sum())
    pred_sum = int(pred.sum())
    dice = (2 * inter) / (pred_sum + gt_total) if (pred_sum + gt_total) else 1.0
    recall = inter / gt_total if gt_total else 1.0
    precision = inter / pred_sum if pred_sum else 1.0
    return {
        "intersection": inter,
        "pred_voxels": pred_sum,
        "gt_voxels": int(gt_total),
        "dice": float(dice),
        "recall": float(recall),
        "precision": float(precision),
    }


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-eval-json", type=Path, default=Path("outputs/eval_two_stage_pipeline_subset50_fixed_full.json"))
    parser.add_argument("--stage1-summary", type=Path, default=Path("outputs/stage1_voxtell_baseline_subset50_fixed/summary.json"))
    parser.add_argument(
        "--rerun-proposal-manifest",
        type=Path,
        default=Path("outputs/stage2_feedback_policy_subset50/expand_rerun_proposal_manifest.jsonl"),
    )
    parser.add_argument(
        "--rerun-stage2-manifest",
        type=Path,
        default=Path("outputs/stage2_feedback_expand_rerun_subset50/stage2_result_manifest.jsonl"),
    )
    parser.add_argument("--raw-root", type=Path, default=Path("data/rexgroundingct_2d_repo"))
    parser.add_argument("--stage2-root", type=Path, default=Path("outputs/stage2_feedback_expand_rerun_subset50"))
    parser.add_argument("--output-json", type=Path, default=Path("outputs/eval_stage2_feedback_expand_rerun_subset50.json"))
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/eval_stage2_feedback_expand_rerun_subset50.csv"))
    args = parser.parse_args()

    baseline_by_id = {row["id"]: row for row in load_json(args.baseline_eval_json)["per_prompt"]}
    label_by_id = {}
    for case in load_json(args.stage1_summary):
        for pred in case["predictions"]:
            label_by_id[pred["id"]] = pred["source_label"]

    proposal_by_id = {row["proposal_id"]: row for row in load_jsonl(args.rerun_proposal_manifest)}
    stage2_rows = load_jsonl(args.rerun_stage2_manifest)
    gt_cache = {}
    out_rows = []

    for row in stage2_rows:
        proposal = proposal_by_id[row["proposal_id"]]
        pred_id = proposal["source_prediction_id"]
        baseline = baseline_by_id[pred_id]
        gt_path = args.raw_root / label_by_id[pred_id]
        if gt_path not in gt_cache:
            gt_cache[gt_path] = load_mask(gt_path)
        gt = gt_cache[gt_path]
        bbox = row["expanded_bbox_xyzxyz_exclusive"]
        x1, y1, z1, x2, y2, z2 = bbox
        gt_roi = gt[x1:x2, y1:y2, z1:z2]
        pred_roi = load_mask_roi(args.stage2_root / row["stage2_mask_path"], bbox)
        m = metrics(pred_roi, gt_roi, int(baseline["gt"]["voxels"]))
        original_stage2 = baseline.get("best_stage2") or {"dice": 0.0, "recall": 0.0, "precision": 0.0}
        out_rows.append(
            {
                "id": pred_id,
                "source_proposal_id": proposal["feedback_source_proposal_id"],
                "rerun_proposal_id": row["proposal_id"],
                "stage1_dice": baseline["stage1"]["dice"],
                "original_stage2_dice": original_stage2["dice"],
                "rerun_stage2_dice": m["dice"],
                "delta_rerun_minus_original_stage2": m["dice"] - original_stage2["dice"],
                "delta_rerun_minus_stage1": m["dice"] - baseline["stage1"]["dice"],
                "original_stage2_recall": original_stage2["recall"],
                "rerun_stage2_recall": m["recall"],
                "original_stage2_precision": original_stage2["precision"],
                "rerun_stage2_precision": m["precision"],
                "rerun_pred_voxels": m["pred_voxels"],
                "rerun_touches_border": row["verifier"]["touches_border"],
                "rerun_foreground_ratio": row["verifier"]["foreground_ratio"],
                "prompt": baseline["prompt"],
            }
        )

    improved = sum(1 for row in out_rows if row["delta_rerun_minus_original_stage2"] > 0.01)
    worsened = sum(1 for row in out_rows if row["delta_rerun_minus_original_stage2"] < -0.01)
    avg_delta = sum(row["delta_rerun_minus_original_stage2"] for row in out_rows) / len(out_rows) if out_rows else 0.0
    summary = {
        "num_rerun": len(out_rows),
        "improved_vs_original_stage2": improved,
        "worsened_vs_original_stage2": worsened,
        "avg_delta_rerun_minus_original_stage2": avg_delta,
        "rows": out_rows,
    }
    write_json(args.output_json, summary)
    write_csv(args.output_csv, out_rows)
    print(args.output_json.resolve())
    print(args.output_csv.resolve())


if __name__ == "__main__":
    main()
