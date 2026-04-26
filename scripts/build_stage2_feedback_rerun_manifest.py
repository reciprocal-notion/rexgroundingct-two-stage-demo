from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def expand_box(box: list[int], image_shape: list[int], margin_xyz: list[int]) -> list[int]:
    x1, y1, z1, x2, y2, z2 = box
    sx, sy, sz = image_shape
    mx, my, mz = margin_xyz
    return [
        max(0, x1 - mx),
        max(0, y1 - my),
        max(0, z1 - mz),
        min(sx, x2 + mx),
        min(sy, y2 + my),
        min(sz, z2 + mz),
    ]


def box_size(box: list[int]) -> list[int]:
    x1, y1, z1, x2, y2, z2 = box
    return [x2 - x1, y2 - y1, z2 - z1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--policy-decisions",
        type=Path,
        default=Path("outputs/stage2_feedback_policy_subset50/policy_decisions.jsonl"),
    )
    parser.add_argument(
        "--proposal-manifest",
        type=Path,
        default=Path("outputs/stage1_voxtell_proposals_subset50_fixed/proposal_manifest.jsonl"),
    )
    parser.add_argument(
        "--output-manifest",
        type=Path,
        default=Path("outputs/stage2_feedback_policy_subset50/expand_rerun_proposal_manifest.jsonl"),
    )
    parser.add_argument("--expand-x", type=int, default=24)
    parser.add_argument("--expand-y", type=int, default=24)
    parser.add_argument("--expand-z", type=int, default=12)
    args = parser.parse_args()

    decisions = load_jsonl(args.policy_decisions)
    needs_rerun = {
        row["best_stage2_proposal_id"]: row
        for row in decisions
        if row["action"] == "needs_expand_rerun" and row.get("best_stage2_proposal_id")
    }
    proposals = {row["proposal_id"]: row for row in load_jsonl(args.proposal_manifest)}

    out_rows = []
    margin = [args.expand_x, args.expand_y, args.expand_z]
    for proposal_id, decision in needs_rerun.items():
        if proposal_id not in proposals:
            continue
        row = dict(proposals[proposal_id])
        old_box = row["expanded_bbox_xyzxyz_exclusive"]
        new_box = expand_box(old_box, row["image_shape_xyz"], margin)
        row["proposal_id"] = f"{proposal_id}_fb_expand"
        row["feedback_source_proposal_id"] = proposal_id
        row["feedback_action"] = "needs_expand_rerun"
        row["feedback_reasons"] = decision["reasons"]
        row["feedback_original_expanded_bbox_xyzxyz_exclusive"] = old_box
        row["expanded_bbox_xyzxyz_exclusive"] = new_box
        row["feedback_expand_margin_xyz"] = margin
        row["bbox_size_xyz"] = box_size(new_box)
        row["proposal_score"] = float(row.get("proposal_score", 0.0))
        out_rows.append(row)

    write_jsonl(args.output_manifest, out_rows)
    print(args.output_manifest.resolve())
    print(f"rerun proposals: {len(out_rows)}")


if __name__ == "__main__":
    main()
