import argparse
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


def save_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_mask(path: Path, axis_order: str = "xyz") -> np.ndarray:
    arr = np.asarray(nib.load(str(path)).dataobj) > 0
    if axis_order == "xyz":
        return arr
    if axis_order == "zyx":
        return np.transpose(arr, (2, 1, 0))
    raise ValueError(f"unsupported axis order: {axis_order}")


def load_mask_roi(path: Path, bbox_xyzxyz: list[int], axis_order: str = "xyz") -> np.ndarray:
    img = nib.load(str(path))
    x1, y1, z1, x2, y2, z2 = bbox_xyzxyz
    arr = np.asarray(img.dataobj[x1:x2, y1:y2, z1:z2]) > 0
    if axis_order == "xyz":
        return arr
    if axis_order == "zyx":
        return np.transpose(arr, (2, 1, 0))
    raise ValueError(f"unsupported axis order: {axis_order}")


def maybe_align_to_reference(mask_xyz: np.ndarray, reference_xyz: np.ndarray) -> np.ndarray:
    if mask_xyz.shape == reference_xyz.shape:
        return mask_xyz
    transposed = np.transpose(mask_xyz, (2, 1, 0))
    if transposed.shape == reference_xyz.shape:
        return transposed
    raise ValueError(
        f"mask shape {mask_xyz.shape} cannot be aligned to reference shape {reference_xyz.shape}"
    )


def segmentation_metrics(pred_xyz: np.ndarray, gt_xyz: np.ndarray) -> dict:
    inter = int(np.logical_and(pred_xyz, gt_xyz).sum())
    pred_sum = int(pred_xyz.sum())
    gt_sum = int(gt_xyz.sum())
    dice = (2 * inter) / (pred_sum + gt_sum) if (pred_sum + gt_sum) > 0 else 1.0
    recall = inter / gt_sum if gt_sum > 0 else 1.0
    precision = inter / pred_sum if pred_sum > 0 else 1.0
    return {
        "intersection": inter,
        "pred_voxels": pred_sum,
        "gt_voxels": gt_sum,
        "dice": float(dice),
        "recall": float(recall),
        "precision": float(precision),
    }


def segmentation_metrics_with_gt_total(pred_roi_xyz: np.ndarray, gt_roi_xyz: np.ndarray, gt_total: int) -> dict:
    inter = int(np.logical_and(pred_roi_xyz, gt_roi_xyz).sum())
    pred_sum = int(pred_roi_xyz.sum())
    gt_sum = int(gt_total)
    dice = (2 * inter) / (pred_sum + gt_sum) if (pred_sum + gt_sum) > 0 else 1.0
    recall = inter / gt_sum if gt_sum > 0 else 1.0
    precision = inter / pred_sum if pred_sum > 0 else 1.0
    return {
        "intersection": inter,
        "pred_voxels": pred_sum,
        "gt_voxels": gt_sum,
        "dice": float(dice),
        "recall": float(recall),
        "precision": float(precision),
    }


def bbox_from_mask(mask_xyz: np.ndarray) -> list[int] | None:
    coords = np.argwhere(mask_xyz)
    if coords.size == 0:
        return None
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0) + 1
    return [int(mins[0]), int(mins[1]), int(mins[2]), int(maxs[0]), int(maxs[1]), int(maxs[2])]


def box_iou(a: list[int] | None, b: list[int] | None) -> float:
    if a is None or b is None:
        return 0.0
    ax1, ay1, az1, ax2, ay2, az2 = a
    bx1, by1, bz1, bx2, by2, bz2 = b
    ix1, iy1, iz1 = max(ax1, bx1), max(ay1, by1), max(az1, bz1)
    ix2, iy2, iz2 = min(ax2, bx2), min(ay2, by2), min(az2, bz2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1) * max(0, iz2 - iz1)
    va = max(0, ax2 - ax1) * max(0, ay2 - ay1) * max(0, az2 - az1)
    vb = max(0, bx2 - bx1) * max(0, by2 - by1) * max(0, bz2 - bz1)
    denom = va + vb - inter
    return float(inter / denom) if denom > 0 else 0.0


def proposal_hits_gt(proposal_box: list[int], gt_xyz: np.ndarray) -> bool:
    x1, y1, z1, x2, y2, z2 = proposal_box
    return bool(gt_xyz[x1:x2, y1:y2, z1:z2].any())


def proposal_gt_coverage(proposal_box: list[int], gt_xyz: np.ndarray, gt_total: int) -> dict:
    x1, y1, z1, x2, y2, z2 = proposal_box
    gt_voxels_in_box = int(gt_xyz[x1:x2, y1:y2, z1:z2].sum())
    coverage = gt_voxels_in_box / gt_total if gt_total > 0 else 1.0
    return {
        "gt_voxels_in_box": gt_voxels_in_box,
        "gt_coverage": float(coverage),
    }


def mean_or_zero(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1-summary", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, default=Path("data/rexgroundingct_2d_repo"))
    parser.add_argument("--stage1-root", type=Path, default=Path("outputs/stage1_voxtell_baseline"))
    parser.add_argument("--proposal-manifest", type=Path, default=None)
    parser.add_argument("--stage2-manifest", type=Path, default=None)
    parser.add_argument("--stage2-root", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    stage1_summary = load_json(args.stage1_summary)
    proposal_rows = load_jsonl(args.proposal_manifest) if args.proposal_manifest else []
    stage2_rows = load_jsonl(args.stage2_manifest) if args.stage2_manifest else []

    proposals_by_pred = {}
    for row in proposal_rows:
        proposals_by_pred.setdefault(row["source_prediction_id"], []).append(row)

    stage2_by_pred = {}
    for row in stage2_rows:
        stage2_by_pred.setdefault(row["source_prediction_id"], []).append(row)

    per_prompt = []
    stage1_dices = []
    stage1_recalls = []
    proposal_recalls = []
    stage2_best_dices = []
    stage2_best_recalls = []
    gt_cache = {}

    for case in stage1_summary:
        for pred in case["predictions"]:
            gt_path = args.raw_root / pred["source_label"]
            stage1_path = args.stage1_root / pred["mask_path"]
            gt_cache_key = str(gt_path)
            if gt_cache_key not in gt_cache:
                gt_cache[gt_cache_key] = load_mask(gt_path, axis_order="xyz")
            gt_xyz = gt_cache[gt_cache_key]
            stage1_xyz = load_mask(stage1_path, axis_order=pred.get("mask_axis_order", "xyz"))
            stage1_xyz = maybe_align_to_reference(stage1_xyz, gt_xyz)

            stage1_metrics = segmentation_metrics(stage1_xyz, gt_xyz)
            gt_bbox = bbox_from_mask(gt_xyz)
            stage1_bbox = bbox_from_mask(stage1_xyz)

            proposals = proposals_by_pred.get(pred["id"], [])
            proposal_coverages = []
            proposal_coverage_by_id = {}
            for p in proposals:
                coverage = proposal_gt_coverage(
                    p["expanded_bbox_xyzxyz_exclusive"],
                    gt_xyz,
                    stage1_metrics["gt_voxels"],
                )
                coverage_with_id = {
                    "proposal_id": p["proposal_id"],
                    **coverage,
                }
                proposal_coverages.append(coverage_with_id)
                proposal_coverage_by_id[p["proposal_id"]] = coverage

            proposal_hit = any(c["gt_voxels_in_box"] > 0 for c in proposal_coverages)
            best_gt_coverage = max((c["gt_coverage"] for c in proposal_coverages), default=0.0)
            mean_gt_coverage = mean_or_zero([c["gt_coverage"] for c in proposal_coverages])
            best_gt_coverage_proposal_id = max(
                proposal_coverages,
                key=lambda c: c["gt_coverage"],
                default={"proposal_id": None},
            )["proposal_id"]
            best_proposal_box_iou = max(
                (box_iou(p["expanded_bbox_xyzxyz_exclusive"], gt_bbox) for p in proposals),
                default=0.0,
            )

            best_stage2 = None
            if args.stage2_root:
                for row in stage2_by_pred.get(pred["id"], []):
                    bbox = row["expanded_bbox_xyzxyz_exclusive"]
                    x1, y1, z1, x2, y2, z2 = bbox
                    gt_roi_xyz = gt_xyz[x1:x2, y1:y2, z1:z2]
                    stage2_roi_xyz = load_mask_roi(args.stage2_root / row["stage2_mask_path"], bbox, axis_order="xyz")
                    metrics = segmentation_metrics_with_gt_total(stage2_roi_xyz, gt_roi_xyz, stage1_metrics["gt_voxels"])
                    candidate = {
                        "proposal_id": row["proposal_id"],
                        "proposal_gt_coverage": proposal_coverage_by_id.get(
                            row["proposal_id"],
                            {"gt_voxels_in_box": 0, "gt_coverage": 0.0},
                        )["gt_coverage"],
                        "proposal_gt_voxels_in_box": proposal_coverage_by_id.get(
                            row["proposal_id"],
                            {"gt_voxels_in_box": 0, "gt_coverage": 0.0},
                        )["gt_voxels_in_box"],
                        **metrics,
                    }
                    if best_stage2 is None or candidate["dice"] > best_stage2["dice"]:
                        best_stage2 = candidate

            per_prompt.append(
                {
                    "id": pred["id"],
                    "image": case["image"],
                    "prompt": pred["prompt"],
                    "entity_count": pred.get("entity_count"),
                    "stage1": {
                        **stage1_metrics,
                        "bbox_xyzxyz_exclusive": stage1_bbox,
                    },
                    "gt": {
                        "bbox_xyzxyz_exclusive": gt_bbox,
                        "voxels": stage1_metrics["gt_voxels"],
                    },
                    "proposal": {
                        "num_proposals": len(proposals),
                        "proposal_recall": bool(proposal_hit),
                        "best_box_iou": float(best_proposal_box_iou),
                        "best_gt_coverage": float(best_gt_coverage),
                        "mean_gt_coverage": float(mean_gt_coverage),
                        "best_gt_coverage_proposal_id": best_gt_coverage_proposal_id,
                        "proposal_coverages": proposal_coverages,
                    },
                    "best_stage2": best_stage2,
                }
            )

            stage1_dices.append(stage1_metrics["dice"])
            stage1_recalls.append(stage1_metrics["recall"])
            proposal_recalls.append(1.0 if proposal_hit else 0.0)
            if best_stage2 is not None:
                stage2_best_dices.append(best_stage2["dice"])
                stage2_best_recalls.append(best_stage2["recall"])

    payload = {
        "summary": {
            "num_prompts": len(per_prompt),
            "avg_stage1_dice": mean_or_zero(stage1_dices),
            "avg_stage1_recall": mean_or_zero(stage1_recalls),
            "proposal_recall": mean_or_zero(proposal_recalls),
            "avg_best_stage2_dice": mean_or_zero(stage2_best_dices),
            "avg_best_stage2_recall": mean_or_zero(stage2_best_recalls),
        },
        "per_prompt": per_prompt,
    }
    save_json(args.output_json, payload)
    print(args.output_json.resolve())


if __name__ == "__main__":
    main()
