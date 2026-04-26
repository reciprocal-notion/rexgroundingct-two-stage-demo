from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage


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


def load_mask(path: Path, axis_order: str = "xyz") -> np.ndarray:
    arr = np.asarray(nib.load(str(path)).dataobj) > 0
    if axis_order == "xyz":
        return arr
    if axis_order == "zyx":
        return np.transpose(arr, (2, 1, 0))
    raise ValueError(f"unsupported axis_order={axis_order}")


def load_mask_roi(path: Path, bbox: list[int]) -> np.ndarray:
    img = nib.load(str(path))
    x1, y1, z1, x2, y2, z2 = bbox
    return np.asarray(img.dataobj[x1:x2, y1:y2, z1:z2]) > 0


def maybe_align(mask: np.ndarray, reference: np.ndarray) -> np.ndarray:
    if mask.shape == reference.shape:
        return mask
    transposed = np.transpose(mask, (2, 1, 0))
    if transposed.shape == reference.shape:
        return transposed
    raise ValueError(f"cannot align mask shape {mask.shape} to reference {reference.shape}")


def metrics_from_counts(intersection: int, pred_voxels: int, gt_voxels: int) -> dict:
    dice = (2 * intersection) / (pred_voxels + gt_voxels) if (pred_voxels + gt_voxels) else 1.0
    recall = intersection / gt_voxels if gt_voxels else 1.0
    precision = intersection / pred_voxels if pred_voxels else 1.0
    return {
        "intersection": int(intersection),
        "pred_voxels": int(pred_voxels),
        "gt_voxels": int(gt_voxels),
        "dice": float(dice),
        "recall": float(recall),
        "precision": float(precision),
    }


def connected_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    structure = ndimage.generate_binary_structure(rank=3, connectivity=3)
    return ndimage.label(mask.astype(bool), structure=structure)


def instance_counts(pred: np.ndarray, gt: np.ndarray, iou_threshold: float) -> dict:
    pred_lab, num_pred = connected_components(pred)
    gt_lab, num_gt = connected_components(gt)
    if num_pred == 0 or num_gt == 0:
        tp = 0
        fp = num_pred
        fn = num_gt
        return {"tp": tp, "fp": fp, "fn": fn, "num_pred_instances": num_pred, "num_gt_instances": num_gt}

    pred_sizes = np.bincount(pred_lab.ravel())
    gt_sizes = np.bincount(gt_lab.ravel())
    overlap_mask = (pred_lab > 0) & (gt_lab > 0)
    pairs = np.stack([pred_lab[overlap_mask], gt_lab[overlap_mask]], axis=1)
    if pairs.size == 0:
        return {"tp": 0, "fp": num_pred, "fn": num_gt, "num_pred_instances": num_pred, "num_gt_instances": num_gt}

    pair_ids, overlap_counts = np.unique(pairs, axis=0, return_counts=True)
    candidates = []
    for (pred_id, gt_id), overlap in zip(pair_ids, overlap_counts):
        pred_id = int(pred_id)
        gt_id = int(gt_id)
        overlap = int(overlap)
        union = int(pred_sizes[pred_id] + gt_sizes[gt_id] - overlap)
        iou = overlap / union if union else 0.0
        if iou >= iou_threshold:
            candidates.append((iou, overlap, pred_id, gt_id))

    candidates.sort(reverse=True)
    matched_pred = set()
    matched_gt = set()
    tp = 0
    for _iou, _overlap, pred_id, gt_id in candidates:
        if pred_id in matched_pred or gt_id in matched_gt:
            continue
        matched_pred.add(pred_id)
        matched_gt.add(gt_id)
        tp += 1

    fp = num_pred - tp
    fn = num_gt - tp
    return {"tp": tp, "fp": fp, "fn": fn, "num_pred_instances": num_pred, "num_gt_instances": num_gt}


def bbox_from_mask(mask: np.ndarray) -> list[int] | None:
    coords = np.argwhere(mask)
    if coords.size == 0:
        return None
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0) + 1
    return [int(mins[0]), int(mins[1]), int(mins[2]), int(maxs[0]), int(maxs[1]), int(maxs[2])]


def union_boxes(a: list[int] | None, b: list[int] | None) -> list[int] | None:
    if a is None:
        return b
    if b is None:
        return a
    return [
        min(a[0], b[0]),
        min(a[1], b[1]),
        min(a[2], b[2]),
        max(a[3], b[3]),
        max(a[4], b[4]),
        max(a[5], b[5]),
    ]


def crop_to_box(mask: np.ndarray, bbox: list[int]) -> np.ndarray:
    x1, y1, z1, x2, y2, z2 = bbox
    return mask[x1:x2, y1:y2, z1:z2]


def read_stage1_index(stage1_summary_path: Path) -> dict:
    out = {}
    for case in load_json(stage1_summary_path):
        for pred in case["predictions"]:
            out[pred["id"]] = {
                "source_label": pred["source_label"],
                "mask_path": pred["mask_path"],
                "mask_axis_order": pred.get("mask_axis_order", "xyz"),
            }
    return out


def read_stage2_index(manifest_path: Path) -> dict:
    return {row["proposal_id"]: row for row in load_jsonl(manifest_path)}


def compute_for_kind(
    *,
    kind: str,
    rows: list[dict],
    stage1_index: dict,
    original_stage2_index: dict,
    rerun_stage2_index: dict,
    raw_root: Path,
    stage1_root: Path,
    original_stage2_root: Path,
    rerun_stage2_root: Path,
    iou_threshold: float,
) -> dict:
    gt_cache = {}
    pred_cache = {}
    total_inter = 0
    total_pred = 0
    total_gt = 0
    hit_count = 0
    evaluated = 0
    inst_total = {"tp": 0, "fp": 0, "fn": 0, "num_pred_instances": 0, "num_gt_instances": 0}

    for row in rows:
        pred_id = row["id"]
        gt_path = raw_root / stage1_index[pred_id]["source_label"]
        gt_key = str(gt_path)
        if gt_key not in gt_cache:
            gt_cache[gt_key] = load_mask(gt_path)
        gt = gt_cache[gt_key]

        pred = None
        pred_bbox = None
        if kind == "stage1":
            total_inter += int(row["stage1"]["intersection"])
            total_pred += int(row["stage1"]["pred_voxels"])
            total_gt += int(row["stage1"]["gt_voxels"])
            hit_count += 1 if int(row["stage1"]["intersection"]) > 0 else 0
            mask_path = stage1_root / stage1_index[pred_id]["mask_path"]
            key = ("stage1", str(mask_path), stage1_index[pred_id]["mask_axis_order"])
            if key not in pred_cache:
                pred_cache[key] = maybe_align(load_mask(mask_path, stage1_index[pred_id]["mask_axis_order"]), gt)
            pred = pred_cache[key]
            pred_bbox = bbox_from_mask(pred)
        elif kind == "original_stage2":
            best = row.get("best_stage2")
            if best:
                total_inter += int(best["intersection"])
                total_pred += int(best["pred_voxels"])
                total_gt += int(best["gt_voxels"])
                hit_count += 1 if int(best["intersection"]) > 0 else 0
                stage2_row = original_stage2_index[best["proposal_id"]]
                mask_path = original_stage2_root / stage2_row["stage2_mask_path"]
                bbox = stage2_row["expanded_bbox_xyzxyz_exclusive"]
                key = ("original_stage2_roi", str(mask_path), tuple(bbox))
                if key not in pred_cache:
                    pred_cache[key] = load_mask_roi(mask_path, bbox)
                pred = pred_cache[key]
                pred_bbox = bbox_from_mask(pred)
                gt = crop_to_box(gt, bbox)
        elif kind == "feedback_selected":
            selected = row.get("selected_stage2")
            if selected:
                total_inter += int(selected.get("intersection", round(float(selected["recall"]) * int(row["gt"]["voxels"]))))
                total_pred += int(selected["pred_voxels"])
                total_gt += int(row["gt"]["voxels"])
                hit_count += 1 if float(selected["recall"]) > 0 else 0
                proposal_id = selected["proposal_id"]
                if proposal_id in rerun_stage2_index:
                    stage2_row = rerun_stage2_index[proposal_id]
                    root = rerun_stage2_root
                    cache_kind = "rerun_stage2_roi"
                else:
                    stage2_row = original_stage2_index[proposal_id]
                    root = original_stage2_root
                    cache_kind = "original_stage2_roi"
                mask_path = root / stage2_row["stage2_mask_path"]
                bbox = stage2_row["expanded_bbox_xyzxyz_exclusive"]
                key = (cache_kind, str(mask_path), tuple(bbox))
                if key not in pred_cache:
                    pred_cache[key] = load_mask_roi(mask_path, bbox)
                pred = pred_cache[key]
                pred_bbox = bbox_from_mask(pred)
                gt = crop_to_box(gt, bbox)
            else:
                total_gt += int(row["gt"]["voxels"])
        else:
            raise ValueError(f"unsupported kind={kind}")

        if pred is None:
            # Instance fn count still needs the GT component count.
            pred = np.zeros_like(gt, dtype=bool)
            pred_bbox = None
            if kind in {"stage1", "original_stage2"}:
                total_gt += int(row["gt"]["voxels"])

        evaluated += 1

        gt_bbox = bbox_from_mask(gt)
        inst_box = union_boxes(pred_bbox, gt_bbox)
        if inst_box is not None:
            pred_for_inst = crop_to_box(pred, inst_box)
            gt_for_inst = crop_to_box(gt, inst_box)
        else:
            pred_for_inst = pred
            gt_for_inst = gt
        inst = instance_counts(pred_for_inst, gt_for_inst, iou_threshold)
        for key in inst_total:
            inst_total[key] += inst[key]

    voxel = metrics_from_counts(total_inter, total_pred, total_gt)
    inst_precision = inst_total["tp"] / (inst_total["tp"] + inst_total["fp"]) if (inst_total["tp"] + inst_total["fp"]) else 0.0
    inst_recall = inst_total["tp"] / (inst_total["tp"] + inst_total["fn"]) if (inst_total["tp"] + inst_total["fn"]) else 0.0
    inst_f1 = (
        2 * inst_precision * inst_recall / (inst_precision + inst_recall)
        if (inst_precision + inst_recall)
        else 0.0
    )
    return {
        "num_prompts": evaluated,
        "global_dice": voxel["dice"],
        "global_recall": voxel["recall"],
        "global_precision": voxel["precision"],
        "global_hit_rate": hit_count / evaluated if evaluated else 0.0,
        "instance_precision": inst_precision,
        "instance_recall": inst_recall,
        "instance_f1": inst_f1,
        "instance_tp": inst_total["tp"],
        "instance_fp": inst_total["fp"],
        "instance_fn": inst_total["fn"],
        "num_pred_instances": inst_total["num_pred_instances"],
        "num_gt_instances": inst_total["num_gt_instances"],
        "voxel_intersection": voxel["intersection"],
        "voxel_pred": voxel["pred_voxels"],
        "voxel_gt": voxel["gt_voxels"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selected-eval-json", type=Path, default=Path("outputs/stage2_feedback_selected_subset50_eval.json"))
    parser.add_argument("--stage1-summary", type=Path, default=Path("outputs/stage1_voxtell_baseline_subset50_fixed/summary.json"))
    parser.add_argument("--raw-root", type=Path, default=Path("data/rexgroundingct_2d_repo"))
    parser.add_argument("--stage1-root", type=Path, default=Path("outputs/stage1_voxtell_baseline_subset50_fixed"))
    parser.add_argument(
        "--original-stage2-manifest",
        type=Path,
        default=Path("outputs/stage2_on_stage1_proposals_subset50_fixed/stage2_result_manifest.jsonl"),
    )
    parser.add_argument("--original-stage2-root", type=Path, default=Path("outputs/stage2_on_stage1_proposals_subset50_fixed"))
    parser.add_argument(
        "--rerun-stage2-manifest",
        type=Path,
        default=Path("outputs/stage2_feedback_expand_rerun_subset50/stage2_result_manifest.jsonl"),
    )
    parser.add_argument("--rerun-stage2-root", type=Path, default=Path("outputs/stage2_feedback_expand_rerun_subset50"))
    parser.add_argument("--iou-threshold", type=float, default=1e-12)
    parser.add_argument("--output-json", type=Path, default=Path("outputs/final_global_instance_metrics_subset50.json"))
    args = parser.parse_args()

    rows = load_json(args.selected_eval_json)["per_prompt"]
    stage1_index = read_stage1_index(args.stage1_summary)
    original_stage2_index = read_stage2_index(args.original_stage2_manifest)
    rerun_stage2_index = read_stage2_index(args.rerun_stage2_manifest)

    result = {
        "definition": {
            "global_dice": "micro-average voxel Dice over all prompts: 2*sum(intersection)/(sum(pred_voxels)+sum(gt_voxels))",
            "global_hit_rate": "prompt-level rate with any voxel intersection between prediction and GT",
            "instance_metrics": "3D connected-component matching between prediction and GT; greedy one-to-one matching with IoU threshold",
            "instance_iou_threshold": args.iou_threshold,
            "missing_stage2": "treated as empty prediction",
        },
        "metrics": {},
    }
    for kind in ["stage1", "original_stage2", "feedback_selected"]:
        result["metrics"][kind] = compute_for_kind(
            kind=kind,
            rows=rows,
            stage1_index=stage1_index,
            original_stage2_index=original_stage2_index,
            rerun_stage2_index=rerun_stage2_index,
            raw_root=args.raw_root,
            stage1_root=args.stage1_root,
            original_stage2_root=args.original_stage2_root,
            rerun_stage2_root=args.rerun_stage2_root,
            iou_threshold=args.iou_threshold,
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.output_json.resolve())


if __name__ == "__main__":
    main()
