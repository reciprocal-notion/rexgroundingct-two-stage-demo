import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def box_iou_xyz(box_a, box_b):
    ax1, ay1, az1, ax2, ay2, az2 = box_a
    bx1, by1, bz1, bx2, by2, bz2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    iz1 = max(az1, bz1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iz2 = min(az2, bz2)

    inter_x = max(0, ix2 - ix1)
    inter_y = max(0, iy2 - iy1)
    inter_z = max(0, iz2 - iz1)
    inter = inter_x * inter_y * inter_z

    vol_a = max(0, ax2 - ax1) * max(0, ay2 - ay1) * max(0, az2 - az1)
    vol_b = max(0, bx2 - bx1) * max(0, by2 - by1) * max(0, bz2 - bz1)
    union = vol_a + vol_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def load_mask(path: Path):
    return np.asarray(nib.load(str(path)).dataobj).astype(bool)


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray):
    inter = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    if union == 0:
        return 0.0
    return float(inter / union)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("outputs/stage2_on_stage1_proposals_fullcase/stage2_result_manifest.jsonl"),
    )
    parser.add_argument(
        "--proposal-manifest",
        type=Path,
        default=Path("outputs/stage1_voxtell_proposals/proposal_manifest.jsonl"),
    )
    parser.add_argument(
        "--mask-root",
        type=Path,
        default=Path("outputs/stage2_on_stage1_proposals_fullcase"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/stage2_on_stage1_proposals_dedup"),
    )
    parser.add_argument("--box-iou-threshold", type=float, default=0.6)
    parser.add_argument("--mask-iou-threshold", type=float, default=0.5)
    parser.add_argument("--min-foreground-voxels", type=int, default=100)
    args = parser.parse_args()

    proposal_rows = {row["proposal_id"]: row for row in load_jsonl(args.proposal_manifest)}
    rows = load_jsonl(args.manifest)

    merged_rows = []
    for row in rows:
        proposal_meta = proposal_rows.get(row["proposal_id"], {})
        merged = dict(row)
        merged["prompt"] = proposal_meta.get("prompt", row.get("prompt"))
        merged["source_prediction_id"] = proposal_meta.get("source_prediction_id", row.get("source_prediction_id"))
        merged["proposal_score"] = proposal_meta.get("proposal_score")
        merged["source_label"] = proposal_meta.get("source_label")
        merged["entity_count"] = proposal_meta.get("entity_count")
        merged["bbox_xyzxyz_exclusive"] = proposal_meta.get("bbox_xyzxyz_exclusive")
        merged_rows.append(merged)

    grouped = {}
    for row in merged_rows:
        grouped.setdefault(row["source_case_image"], []).append(row)

    keep_rows = []
    all_decisions = []

    for case_image, case_rows in grouped.items():
        sorted_rows = sorted(
            case_rows,
            key=lambda r: (
                -int(r["verifier"]["foreground_voxels"]),
                r["proposal_id"],
            ),
        )

        kept_for_case = []
        kept_masks = {}

        for row in sorted_rows:
            fg = int(row["verifier"]["foreground_voxels"])
            decision = {
                "proposal_id": row["proposal_id"],
                "source_case_image": case_image,
                "foreground_voxels": fg,
                "decision": "keep",
                "reason": "passed",
                "matched_proposal_id": None,
                "box_iou": None,
                "mask_iou": None,
            }

            if fg < args.min_foreground_voxels:
                decision["decision"] = "drop"
                decision["reason"] = "foreground_too_small"
                all_decisions.append(decision)
                continue

            current_box = row["expanded_bbox_xyzxyz_exclusive"]
            current_mask = None

            duplicate_found = False
            for kept in kept_for_case:
                kept_box = kept["expanded_bbox_xyzxyz_exclusive"]
                biou = box_iou_xyz(current_box, kept_box)
                miou = None

                if biou >= args.box_iou_threshold:
                    current_mask = current_mask or load_mask(args.mask_root / row["stage2_mask_path"])
                    if kept["proposal_id"] not in kept_masks:
                        kept_masks[kept["proposal_id"]] = load_mask(args.mask_root / kept["stage2_mask_path"])
                    miou = mask_iou(current_mask, kept_masks[kept["proposal_id"]])

                    if miou >= args.mask_iou_threshold:
                        decision["decision"] = "drop"
                        decision["reason"] = "duplicate"
                        decision["matched_proposal_id"] = kept["proposal_id"]
                        decision["box_iou"] = biou
                        decision["mask_iou"] = miou
                        duplicate_found = True
                        break

            if not duplicate_found:
                kept_for_case.append(row)
                keep_rows.append(row)

            all_decisions.append(decision)

    args.output_root.mkdir(parents=True, exist_ok=True)
    kept_manifest = args.output_root / "dedup_kept_manifest.jsonl"
    decision_manifest = args.output_root / "dedup_decisions.jsonl"
    summary_path = args.output_root / "dedup_summary.json"

    save_jsonl(kept_manifest, keep_rows)
    save_jsonl(decision_manifest, all_decisions)

    summary = {
        "input_rows": len(merged_rows),
        "kept_rows": len(keep_rows),
        "dropped_rows": len(merged_rows) - len(keep_rows),
        "box_iou_threshold": args.box_iou_threshold,
        "mask_iou_threshold": args.mask_iou_threshold,
        "min_foreground_voxels": args.min_foreground_voxels,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"wrote kept manifest: {kept_manifest.resolve()}")
    print(f"wrote decision manifest: {decision_manifest.resolve()}")
    print(f"wrote summary: {summary_path.resolve()}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
