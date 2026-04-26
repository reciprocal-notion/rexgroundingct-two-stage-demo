import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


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


def proposal_coverage(gt_xyz: np.ndarray, bbox_xyzxyz: list[int], gt_total: int) -> dict:
    x1, y1, z1, x2, y2, z2 = bbox_xyzxyz
    gt_voxels_in_box = int(gt_xyz[x1:x2, y1:y2, z1:z2].sum())
    return {
        "gt_voxels_in_box": gt_voxels_in_box,
        "gt_coverage": float(gt_voxels_in_box / gt_total) if gt_total > 0 else 1.0,
    }


def mean_or_zero(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", type=Path, required=True)
    parser.add_argument("--stage1-summary", type=Path, required=True)
    parser.add_argument("--proposal-manifest", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, default=Path("data/rexgroundingct_2d_repo"))
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    payload = load_json(args.eval_json)
    label_by_pred = {}
    for case in load_json(args.stage1_summary):
        for pred in case["predictions"]:
            label_by_pred[pred["id"]] = pred["source_label"]

    proposals_by_pred = {}
    for row in load_jsonl(args.proposal_manifest):
        proposals_by_pred.setdefault(row["source_prediction_id"], []).append(row)

    gt_cache = {}
    best_coverages = []
    best_stage2_coverages = []
    hit_low_coverage_thresholds = {0.25: 0, 0.5: 0, 0.75: 0, 0.9: 0}

    for row in payload["per_prompt"]:
        proposals = proposals_by_pred.get(row["id"], [])
        source_label = proposals[0]["source_label"] if proposals else label_by_pred[row["id"]]
        gt_path = args.raw_root / source_label

        gt_key = str(gt_path)
        if gt_key not in gt_cache:
            gt_cache[gt_key] = load_mask(gt_path)
        gt_xyz = gt_cache[gt_key]
        gt_total = int(row["gt"]["voxels"])

        coverage_rows = []
        coverage_by_id = {}
        for proposal in proposals:
            coverage = proposal_coverage(gt_xyz, proposal["expanded_bbox_xyzxyz_exclusive"], gt_total)
            coverage_row = {
                "proposal_id": proposal["proposal_id"],
                **coverage,
            }
            coverage_rows.append(coverage_row)
            coverage_by_id[proposal["proposal_id"]] = coverage

        best_coverage_row = max(
            coverage_rows,
            key=lambda item: item["gt_coverage"],
            default={"proposal_id": None, "gt_voxels_in_box": 0, "gt_coverage": 0.0},
        )
        best_coverage = float(best_coverage_row["gt_coverage"])
        row["proposal"]["best_gt_coverage"] = best_coverage
        row["proposal"]["mean_gt_coverage"] = mean_or_zero([c["gt_coverage"] for c in coverage_rows])
        row["proposal"]["best_gt_coverage_proposal_id"] = best_coverage_row["proposal_id"]
        row["proposal"]["proposal_coverages"] = coverage_rows

        if row.get("best_stage2"):
            coverage = coverage_by_id.get(
                row["best_stage2"]["proposal_id"],
                {"gt_voxels_in_box": 0, "gt_coverage": 0.0},
            )
            row["best_stage2"]["proposal_gt_coverage"] = float(coverage["gt_coverage"])
            row["best_stage2"]["proposal_gt_voxels_in_box"] = int(coverage["gt_voxels_in_box"])
            best_stage2_coverages.append(float(coverage["gt_coverage"]))

        best_coverages.append(best_coverage)
        if row["proposal"]["proposal_recall"]:
            for threshold in hit_low_coverage_thresholds:
                if best_coverage < threshold:
                    hit_low_coverage_thresholds[threshold] += 1

    payload["summary"]["avg_best_proposal_gt_coverage"] = mean_or_zero(best_coverages)
    payload["summary"]["avg_best_stage2_proposal_gt_coverage"] = mean_or_zero(best_stage2_coverages)
    payload["summary"]["proposal_hit_but_best_gt_coverage_below"] = {
        str(threshold): count for threshold, count in hit_low_coverage_thresholds.items()
    }
    save_json(args.output_json, payload)
    print(args.output_json.resolve())


if __name__ == "__main__":
    main()
