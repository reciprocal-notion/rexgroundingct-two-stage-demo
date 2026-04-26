import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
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


def load_nifti(path: Path, *, mask: bool = False):
    if path is None or not path.exists():
        return None
    arr = np.asarray(nib.load(str(path)).dataobj)
    if mask:
        return arr > 0
    return arr.astype(np.float32, copy=False)


def window_ct(image: np.ndarray, lo: float = -1000.0, hi: float = 400.0):
    image = np.clip(image, lo, hi)
    return (image - lo) / (hi - lo)


def best_slice(mask: np.ndarray | None, fallback_shape: tuple[int, int, int]):
    if mask is None or not np.any(mask):
        return fallback_shape[2] // 2
    per_slice = mask.sum(axis=(0, 1))
    return int(np.argmax(per_slice))


def crop_bounds(masks: list[np.ndarray | None], shape_xyz: tuple[int, int, int], z: int, margin: int):
    coords = []
    for mask in masks:
        if mask is not None and np.any(mask):
            slice_mask = mask[:, :, z]
            if np.any(slice_mask):
                coords.append(np.argwhere(slice_mask))
    if not coords:
        return 0, shape_xyz[0], 0, shape_xyz[1]
    coords = np.concatenate(coords, axis=0)
    x_min, y_min = coords.min(axis=0)
    x_max, y_max = coords.max(axis=0) + 1
    return (
        max(0, int(x_min) - margin),
        min(shape_xyz[0], int(x_max) + margin),
        max(0, int(y_min) - margin),
        min(shape_xyz[1], int(y_max) + margin),
    )


def crop_slice(arr: np.ndarray | None, bounds, z: int):
    x1, x2, y1, y2 = bounds
    if arr is None:
        return np.zeros((x2 - x1, y2 - y1), dtype=np.float32)
    return arr[x1:x2, y1:y2, z]


def overlay(ax, image_2d, mask_2d, color_cmap, contour_color, title):
    ax.imshow(image_2d.T, cmap="gray", origin="lower")
    if mask_2d is not None and np.any(mask_2d):
        ax.imshow(np.ma.masked_where(~mask_2d.T.astype(bool), mask_2d.T), cmap=color_cmap, alpha=0.5, origin="lower")
        ax.contour(mask_2d.T.astype(float), levels=[0.5], colors=[contour_color], linewidths=1.4, origin="lower")
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def build_indexes(stage1_summary_path: Path, stage2_manifest_path: Path):
    stage1_by_id = {}
    for case in load_json(stage1_summary_path):
        for pred in case["predictions"]:
            stage1_by_id[pred["id"]] = {
                "image": case["image"],
                "stage1_mask_path": pred["mask_path"],
                "source_label": pred["source_label"],
                "prompt": pred["prompt"],
            }

    stage2_by_proposal = {row["proposal_id"]: row for row in load_jsonl(stage2_manifest_path)}
    return stage1_by_id, stage2_by_proposal


def stage2_dice(row):
    return row["best_stage2"]["dice"] if row.get("best_stage2") else 0.0


def stage2_recall(row):
    return row["best_stage2"]["recall"] if row.get("best_stage2") else 0.0


def improvement(row):
    return stage2_dice(row) - row["stage1"]["dice"]


def pick_cases(eval_rows, top_k: int):
    rows_with_stage2 = [r for r in eval_rows if r.get("best_stage2")]
    proposal_hits = [r for r in rows_with_stage2 if r["proposal"]["proposal_recall"]]
    proposal_misses = [r for r in eval_rows if not r["proposal"]["proposal_recall"]]

    categories = {
        "strong_improvement": sorted(rows_with_stage2, key=improvement, reverse=True),
        "strong_degradation": sorted(rows_with_stage2, key=improvement),
        "total_failure": sorted(
            proposal_misses,
            key=lambda r: (r["stage1"]["recall"], r["stage1"]["dice"], stage2_dice(r), r["proposal"]["num_proposals"]),
        ),
        "hit_but_stage2_poor": sorted(
            proposal_hits,
            key=lambda r: (stage2_dice(r), stage2_recall(r), r["stage1"]["recall"]),
        ),
        "best_stage2": sorted(rows_with_stage2, key=stage2_dice, reverse=True),
    }

    picked = []
    for category, rows in categories.items():
        for rank, row in enumerate(rows[:top_k], start=1):
            picked.append((category, rank, row))
    return picked


def plot_case(
    category,
    rank,
    row,
    stage1_info,
    stage2_row,
    raw_root: Path,
    stage1_root: Path,
    stage2_root: Path,
    output_dir: Path,
):
    case_id = row["id"]
    image = load_nifti(raw_root / stage1_info["image"])
    gt = load_nifti(raw_root / stage1_info["source_label"], mask=True)
    stage1 = load_nifti(stage1_root / stage1_info["stage1_mask_path"], mask=True)
    stage2 = load_nifti(stage2_root / stage2_row["stage2_mask_path"], mask=True) if stage2_row else None

    if image is None or gt is None or stage1 is None:
        missing = {
            "image": str(raw_root / stage1_info["image"]),
            "gt": str(raw_root / stage1_info["source_label"]),
            "stage1": str(stage1_root / stage1_info["stage1_mask_path"]),
        }
        raise FileNotFoundError(f"missing required file for {case_id}: {missing}")

    z = best_slice(gt, image.shape)
    bounds = crop_bounds([gt, stage1, stage2], image.shape, z, margin=48)
    image_2d = window_ct(crop_slice(image, bounds, z))

    gt_2d = crop_slice(gt, bounds, z)
    stage1_2d = crop_slice(stage1, bounds, z)
    stage2_2d = crop_slice(stage2, bounds, z) if stage2 is not None else None

    fig, axes = plt.subplots(1, 4, figsize=(18, 5), dpi=150)
    axes[0].imshow(image_2d.T, cmap="gray", origin="lower")
    axes[0].set_title("CT", fontsize=10)
    axes[0].axis("off")
    overlay(axes[1], image_2d, gt_2d, "Reds", "red", "GT")
    overlay(axes[2], image_2d, stage1_2d, "Greens", "lime", f"Stage1 Dice={row['stage1']['dice']:.3f}")
    if row.get("best_stage2"):
        overlay(axes[3], image_2d, stage2_2d, "Blues", "dodgerblue", f"Best Stage2 Dice={row['best_stage2']['dice']:.3f}")
    else:
        overlay(axes[3], image_2d, stage2_2d, "Blues", "dodgerblue", "Best Stage2: None")

    prompt = stage1_info["prompt"]
    if len(prompt) > 110:
        prompt = prompt[:107] + "..."
    fig.suptitle(
        f"{category} #{rank} | {case_id} | z={z} | "
        f"S1 Dice={row['stage1']['dice']:.3f} | S2 Dice={stage2_dice(row):.3f} | "
        f"Delta={improvement(row):+.3f} | Proposal hit={row['proposal']['proposal_recall']}\n{prompt}",
        fontsize=11,
    )
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / f"{category}_{rank:02d}_{case_id}.png"
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


def write_index(output_dir: Path, rows: list[dict]):
    json_path = output_dir / "visualization_index.json"
    csv_path = output_dir / "visualization_index.csv"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "category",
                "rank",
                "id",
                "image",
                "stage1_dice",
                "stage1_recall",
                "stage2_dice",
                "stage2_recall",
                "improvement",
                "proposal_hit",
                "num_proposals",
                "best_gt_coverage",
                "best_stage2_proposal_gt_coverage",
                "best_stage2_proposal_id",
                "png_path",
                "prompt",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(json_path)
    print(csv_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", type=Path, default=Path("outputs/eval_two_stage_pipeline_subset50_fixed_full.json"))
    parser.add_argument("--stage1-summary", type=Path, default=Path("outputs/stage1_voxtell_baseline_subset50_fixed/summary.json"))
    parser.add_argument("--stage2-manifest", type=Path, default=Path("outputs/stage2_on_stage1_proposals_subset50_fixed/stage2_result_manifest.jsonl"))
    parser.add_argument("--raw-root", type=Path, default=Path("data/rexgroundingct_2d_repo"))
    parser.add_argument("--stage1-root", type=Path, default=Path("outputs/stage1_voxtell_baseline_subset50_fixed"))
    parser.add_argument("--stage2-root", type=Path, default=Path("outputs/stage2_on_stage1_proposals_subset50_fixed"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/visualizations"))
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    eval_rows = load_json(args.eval_json)["per_prompt"]
    stage1_by_id, stage2_by_proposal = build_indexes(args.stage1_summary, args.stage2_manifest)

    index_rows = []
    for category, rank, row in pick_cases(eval_rows, args.top_k):
        stage1_info = stage1_by_id[row["id"]]
        stage2_row = None
        if row.get("best_stage2"):
            stage2_row = stage2_by_proposal.get(row["best_stage2"]["proposal_id"])
        png_path = plot_case(
            category,
            rank,
            row,
            stage1_info,
            stage2_row,
            args.raw_root,
            args.stage1_root,
            args.stage2_root,
            args.output_dir,
        )
        index_rows.append(
            {
                "category": category,
                "rank": rank,
                "id": row["id"],
                "image": row["image"],
                "stage1_dice": row["stage1"]["dice"],
                "stage1_recall": row["stage1"]["recall"],
                "stage2_dice": stage2_dice(row),
                "stage2_recall": stage2_recall(row),
                "improvement": improvement(row),
                "proposal_hit": row["proposal"]["proposal_recall"],
                "num_proposals": row["proposal"]["num_proposals"],
                "best_gt_coverage": row["proposal"].get("best_gt_coverage"),
                "best_stage2_proposal_gt_coverage": row["best_stage2"].get("proposal_gt_coverage")
                if row.get("best_stage2")
                else None,
                "best_stage2_proposal_id": row["best_stage2"]["proposal_id"] if row.get("best_stage2") else None,
                "png_path": str(png_path).replace("\\", "/"),
                "prompt": stage1_info["prompt"],
            }
        )
        print(png_path)
    write_index(args.output_dir, index_rows)


if __name__ == "__main__":
    main()
