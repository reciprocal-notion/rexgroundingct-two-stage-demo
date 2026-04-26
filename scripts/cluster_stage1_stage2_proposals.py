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

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1) * max(0, iz2 - iz1)
    vol_a = max(0, ax2 - ax1) * max(0, ay2 - ay1) * max(0, az2 - az1)
    vol_b = max(0, bx2 - bx1) * max(0, by2 - by1) * max(0, bz2 - bz1)
    union = vol_a + vol_b - inter
    return 0.0 if union <= 0 else inter / union


def load_mask(path: Path):
    return np.asarray(nib.load(str(path)).dataobj).astype(bool)


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray):
    inter = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return 0.0 if union == 0 else float(inter / union)


def find_components(neighbors: dict[int, set[int]]):
    visited = set()
    components = []
    for node in neighbors:
        if node in visited:
            continue
        stack = [node]
        comp = []
        visited.add(node)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in neighbors[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        components.append(sorted(comp))
    return components


def representative_score(row: dict):
    verifier = row["verifier"]
    fg = float(verifier["foreground_voxels"])
    ratio = float(verifier["foreground_ratio"])
    touches_border_penalty = -100000.0 if verifier["touches_border"] else 0.0
    proposal_score = float(row.get("proposal_score") or 0.0)
    box = row["expanded_bbox_xyzxyz_exclusive"]
    volume = float(max(0, box[3] - box[0]) * max(0, box[4] - box[1]) * max(0, box[5] - box[2]))
    volume_penalty = 0.001 * volume
    return fg + 1000.0 * ratio + 0.1 * proposal_score + touches_border_penalty - volume_penalty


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
        default=Path("outputs/stage2_on_stage1_proposals_clustered"),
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
        merged["proposal_score"] = proposal_meta.get("proposal_score")
        merged["source_label"] = proposal_meta.get("source_label")
        merged["entity_count"] = proposal_meta.get("entity_count")
        merged["bbox_xyzxyz_exclusive"] = proposal_meta.get("bbox_xyzxyz_exclusive")
        merged_rows.append(merged)

    grouped = {}
    for row in merged_rows:
        grouped.setdefault(row["source_case_image"], []).append(row)

    kept_rows = []
    cluster_rows = []
    member_rows = []

    for case_image, case_rows in grouped.items():
        filtered_rows = [
            row for row in case_rows
            if int(row["verifier"]["foreground_voxels"]) >= args.min_foreground_voxels
        ]
        index_to_row = {idx: row for idx, row in enumerate(filtered_rows)}
        neighbors = {idx: set() for idx in index_to_row}
        mask_cache = {}

        for i in index_to_row:
            for j in index_to_row:
                if j <= i:
                    continue
                row_i = index_to_row[i]
                row_j = index_to_row[j]
                biou = box_iou_xyz(row_i["expanded_bbox_xyzxyz_exclusive"], row_j["expanded_bbox_xyzxyz_exclusive"])
                if biou < args.box_iou_threshold:
                    continue
                if row_i["proposal_id"] not in mask_cache:
                    mask_cache[row_i["proposal_id"]] = load_mask(args.mask_root / row_i["stage2_mask_path"])
                if row_j["proposal_id"] not in mask_cache:
                    mask_cache[row_j["proposal_id"]] = load_mask(args.mask_root / row_j["stage2_mask_path"])
                miou = mask_iou(mask_cache[row_i["proposal_id"]], mask_cache[row_j["proposal_id"]])
                if miou >= args.mask_iou_threshold:
                    neighbors[i].add(j)
                    neighbors[j].add(i)

        components = find_components(neighbors)
        for cluster_idx, comp in enumerate(components):
            cluster_members = [index_to_row[i] for i in comp]
            scored = sorted(
                cluster_members,
                key=lambda r: (representative_score(r), float(r["verifier"]["foreground_voxels"])),
                reverse=True,
            )
            representative = dict(scored[0])
            representative["cluster_id"] = f"{Path(case_image).stem}_cluster_{cluster_idx:03d}"
            representative["cluster_size"] = len(cluster_members)
            kept_rows.append(representative)

            cluster_rows.append(
                {
                    "cluster_id": representative["cluster_id"],
                    "source_case_image": case_image,
                    "cluster_size": len(cluster_members),
                    "representative_proposal_id": representative["proposal_id"],
                    "member_proposal_ids": [m["proposal_id"] for m in cluster_members],
                }
            )
            for member in cluster_members:
                member_rows.append(
                    {
                        "cluster_id": representative["cluster_id"],
                        "source_case_image": case_image,
                        "proposal_id": member["proposal_id"],
                        "is_representative": member["proposal_id"] == representative["proposal_id"],
                        "foreground_voxels": member["verifier"]["foreground_voxels"],
                        "representative_score": representative_score(member),
                    }
                )

    args.output_root.mkdir(parents=True, exist_ok=True)
    kept_manifest = args.output_root / "cluster_representatives.jsonl"
    clusters_manifest = args.output_root / "cluster_summary.jsonl"
    members_manifest = args.output_root / "cluster_members.jsonl"
    summary_path = args.output_root / "cluster_stats.json"

    save_jsonl(kept_manifest, kept_rows)
    save_jsonl(clusters_manifest, cluster_rows)
    save_jsonl(members_manifest, member_rows)
    summary = {
        "input_rows": len(merged_rows),
        "rows_after_min_foreground_filter": len(member_rows),
        "num_clusters": len(cluster_rows),
        "num_representatives": len(kept_rows),
        "box_iou_threshold": args.box_iou_threshold,
        "mask_iou_threshold": args.mask_iou_threshold,
        "min_foreground_voxels": args.min_foreground_voxels,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"wrote representatives: {kept_manifest.resolve()}")
    print(f"wrote clusters: {clusters_manifest.resolve()}")
    print(f"wrote members: {members_manifest.resolve()}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
