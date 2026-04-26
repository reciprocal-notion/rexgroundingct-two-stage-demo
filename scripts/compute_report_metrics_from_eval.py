from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def get_metrics(kind: str, row: dict) -> dict:
    if kind == "stage1":
        return row["stage1"]
    if kind == "original_stage2":
        return row.get("best_stage2") or {
            "intersection": 0,
            "pred_voxels": 0,
            "gt_voxels": row["gt"]["voxels"],
            "dice": 0.0,
            "recall": 0.0,
            "precision": 0.0,
        }
    if kind == "feedback":
        selected = row.get("selected_stage2")
        if not selected:
            return {
                "intersection": 0,
                "pred_voxels": 0,
                "gt_voxels": row["gt"]["voxels"],
                "dice": 0.0,
                "recall": 0.0,
                "precision": 0.0,
            }
        intersection = selected.get("intersection")
        if intersection is None:
            intersection = round(float(selected["recall"]) * int(row["gt"]["voxels"]))
        return {
            "intersection": int(intersection),
            "pred_voxels": int(selected["pred_voxels"]),
            "gt_voxels": int(row["gt"]["voxels"]),
            "dice": float(selected["dice"]),
            "recall": float(selected["recall"]),
            "precision": float(selected["precision"]),
        }
    raise ValueError(f"unsupported kind: {kind}")


def summarize(rows: list[dict], kind: str) -> dict:
    intersection = sum(int(get_metrics(kind, row)["intersection"]) for row in rows)
    pred_voxels = sum(int(get_metrics(kind, row)["pred_voxels"]) for row in rows)
    gt_voxels = sum(int(get_metrics(kind, row)["gt_voxels"]) for row in rows)
    hit = sum(1 for row in rows if int(get_metrics(kind, row)["intersection"]) > 0)
    pred_instances = sum(1 for row in rows if int(get_metrics(kind, row)["pred_voxels"]) > 0)
    gt_instances = len(rows)

    global_dice = (2 * intersection) / (pred_voxels + gt_voxels) if pred_voxels + gt_voxels else 0.0
    global_hit_rate = hit / len(rows) if rows else 0.0
    instance_precision = hit / pred_instances if pred_instances else 0.0
    instance_recall = hit / gt_instances if gt_instances else 0.0
    instance_f1 = (
        2 * instance_precision * instance_recall / (instance_precision + instance_recall)
        if instance_precision + instance_recall
        else 0.0
    )
    return {
        "num_prompts": len(rows),
        "global_dice": global_dice,
        "global_hit_rate": global_hit_rate,
        "instance_precision": instance_precision,
        "instance_recall": instance_recall,
        "instance_f1": instance_f1,
        "tp": hit,
        "pred_instances": pred_instances,
        "gt_instances": gt_instances,
        "voxel_intersection": intersection,
        "voxel_pred": pred_voxels,
        "voxel_gt": gt_voxels,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", type=Path, default=Path("outputs/stage2_feedback_selected_subset50_eval.json"))
    parser.add_argument("--output-json", type=Path, default=Path("outputs/report_metrics_subset50.json"))
    args = parser.parse_args()

    rows = load_json(args.eval_json)["per_prompt"]
    primary_rows = [
        row
        for row in rows
        if not (
            int(row["stage1"]["intersection"]) == 0
            and int(get_metrics("original_stage2", row)["intersection"]) == 0
        )
    ]

    payload = {
        "definitions": {
            "global_dice": "micro-average voxel Dice: 2*sum(intersection)/(sum(pred_voxels)+sum(gt_voxels))",
            "global_hit_rate": "fraction of prompts with any voxel overlap between final prediction and GT",
            "instance_metrics": "prompt-level instance metrics. Each prompt has one GT instance; a non-empty final prediction is one predicted instance; any overlap is TP.",
        },
        "all_202": {
            kind: summarize(rows, kind) for kind in ["stage1", "original_stage2", "feedback"]
        },
        "exclude_stage1_and_original_stage2_all_zero": {
            kind: summarize(primary_rows, kind) for kind in ["stage1", "original_stage2", "feedback"]
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.output_json.resolve())


if __name__ == "__main__":
    main()
