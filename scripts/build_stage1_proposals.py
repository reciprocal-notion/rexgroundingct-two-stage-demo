import argparse
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage


def load_summary(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: dict | list):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def update_progress(
    progress_path: Path | None,
    *,
    processed_prompts: int,
    total_prompts: int,
    current_case: str | None,
    current_prediction_id: str | None,
    proposals: int,
    started_at: float,
):
    if progress_path is None:
        return
    now = time.time()
    elapsed = max(now - started_at, 1e-6)
    eta = None
    if processed_prompts > 0 and processed_prompts < total_prompts:
        eta = (elapsed / processed_prompts) * (total_prompts - processed_prompts)
    payload = {
        "current_step": "build_stage1_proposals",
        "last_updated_at": now,
        "current_case": current_case,
        "current_prediction_id": current_prediction_id,
        "progress_detail": {
            "unit": "prompt",
            "processed": processed_prompts,
            "total": total_prompts,
            "eta_seconds": eta,
            "elapsed_seconds_in_step": elapsed,
            "proposals": proposals,
        },
    }
    write_json(progress_path, payload)


def compute_components(mask_xyz: np.ndarray, connectivity: int):
    nd_conn = 1 if connectivity == 6 else 3
    structure = ndimage.generate_binary_structure(rank=3, connectivity=nd_conn)
    labeled, num_components = ndimage.label(mask_xyz.astype(bool), structure=structure)
    if num_components == 0:
        return
    voxel_counts = np.bincount(labeled.ravel())
    component_slices = ndimage.find_objects(labeled)
    for component_idx in range(1, int(num_components) + 1):
        component_slice = component_slices[component_idx - 1]
        if component_slice is None:
            continue
        voxel_count = int(voxel_counts[component_idx])
        bbox = []
        bbox.extend(int(axis_slice.start) for axis_slice in component_slice)
        bbox.extend(int(axis_slice.stop) for axis_slice in component_slice)
        yield component_idx, voxel_count, bbox, component_slice, labeled


def expand_bbox(bbox_xyzxyz_exclusive: list[int], image_shape_xyz: tuple[int, int, int], margin_xyz: tuple[int, int, int]):
    x1, y1, z1, x2, y2, z2 = bbox_xyzxyz_exclusive
    mx, my, mz = margin_xyz
    return [
        max(0, x1 - mx),
        max(0, y1 - my),
        max(0, z1 - mz),
        min(image_shape_xyz[0], x2 + mx),
        min(image_shape_xyz[1], y2 + my),
        min(image_shape_xyz[2], z2 + mz),
    ]


def save_component_mask(reference_img: nib.Nifti1Image, component_mask_xyz: np.ndarray, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_img = nib.Nifti1Image(component_mask_xyz.astype(np.uint8), affine=reference_img.affine, header=reference_img.header.copy())
    out_img.header.set_data_dtype(np.uint8)
    nib.save(out_img, str(out_path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("outputs/stage1_voxtell_baseline/summary.json"),
    )
    parser.add_argument(
        "--mask-root",
        type=Path,
        default=Path("outputs/stage1_voxtell_baseline"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/stage1_voxtell_proposals"),
    )
    parser.add_argument("--connectivity", type=int, default=26, choices=[6, 26])
    parser.add_argument("--min-component-voxels", type=int, default=20)
    parser.add_argument("--margin-x", type=int, default=6)
    parser.add_argument("--margin-y", type=int, default=6)
    parser.add_argument("--margin-z", type=int, default=3)
    parser.add_argument("--save-component-masks", action="store_true")
    parser.add_argument("--progress-json", type=Path, default=None)
    args = parser.parse_args()

    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    component_mask_root = output_root / "proposal_masks"
    margin_xyz = (args.margin_x, args.margin_y, args.margin_z)

    summary = load_summary(args.summary)
    proposal_rows = []
    case_summaries = []
    total_prompts = sum(len(case_entry["predictions"]) for case_entry in summary)
    processed_prompts = 0
    started_at = time.time()

    proposal_manifest = output_root / "proposal_manifest.jsonl"
    partial_manifest = output_root / "proposal_manifest.partial.jsonl"
    summary_path = output_root / "proposal_summary.json"
    partial_manifest.write_text("", encoding="utf-8")
    update_progress(
        args.progress_json,
        processed_prompts=0,
        total_prompts=total_prompts,
        current_case=None,
        current_prediction_id=None,
        proposals=0,
        started_at=started_at,
    )

    for case_entry in summary:
        case_image = case_entry["image"]
        case_slug = Path(case_image).stem.replace(".nii", "")
        case_proposal_count = 0

        for pred in case_entry["predictions"]:
            mask_path = args.mask_root / pred["mask_path"]
            mask_img = nib.load(str(mask_path))
            mask_xyz = np.asarray(mask_img.dataobj).astype(np.uint8)
            image_shape_xyz = tuple(int(v) for v in mask_xyz.shape)

            prompt_component_rows = []
            for component_idx, voxel_count, bbox, component_slice, labeled in compute_components(mask_xyz, args.connectivity):
                if voxel_count < args.min_component_voxels:
                    continue

                mins = np.array(bbox[:3], dtype=np.int64)
                maxs_exclusive = np.array(bbox[3:], dtype=np.int64)
                expanded_bbox = expand_bbox(bbox, image_shape_xyz, margin_xyz)
                bbox_size_xyz = (maxs_exclusive - mins).tolist()
                center_xyz = ((mins + maxs_exclusive - 1) / 2.0).tolist()

                proposal_id = f"{pred['id']}_prop_{len(prompt_component_rows):03d}"
                proposal_mask_rel = None
                if args.save_component_masks:
                    component_mask = np.zeros_like(mask_xyz, dtype=np.uint8)
                    component_mask[component_slice] = (labeled[component_slice] == component_idx)
                    proposal_mask_rel = Path(case_slug) / f"{proposal_id}.nii.gz"
                    save_component_mask(mask_img, component_mask, component_mask_root / proposal_mask_rel)

                row = {
                    "proposal_id": proposal_id,
                    "source_case_image": case_image,
                    "case_slug": case_slug,
                    "source_prediction_id": pred["id"],
                    "prompt": pred["prompt"],
                    "split": pred["split"],
                    "source_label": pred.get("source_label"),
                    "entity_count": pred.get("entity_count"),
                    "source_voxtell_mask_path": pred["mask_path"],
                    "proposal_mask_path": str(proposal_mask_rel).replace("\\", "/") if proposal_mask_rel else None,
                    "component_index": len(prompt_component_rows),
                    "connectivity": args.connectivity,
                    "voxel_count": voxel_count,
                    "bbox_xyzxyz_exclusive": bbox,
                    "expanded_bbox_xyzxyz_exclusive": expanded_bbox,
                    "bbox_size_xyz": bbox_size_xyz,
                    "center_xyz": center_xyz,
                    "image_shape_xyz": list(image_shape_xyz),
                    "proposal_score": float(voxel_count),
                    "margin_xyz": list(margin_xyz),
                }
                prompt_component_rows.append(row)

            for idx, row in enumerate(prompt_component_rows):
                row["num_components_for_prompt"] = len(prompt_component_rows)
                row["component_index"] = idx
                proposal_rows.append(row)
                with partial_manifest.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            case_proposal_count += len(prompt_component_rows)
            processed_prompts += 1
            update_progress(
                args.progress_json,
                processed_prompts=processed_prompts,
                total_prompts=total_prompts,
                current_case=case_image,
                current_prediction_id=pred["id"],
                proposals=len(proposal_rows),
                started_at=started_at,
            )

        case_summaries.append(
            {
                "image": case_image,
                "num_prompts": case_entry["num_prompts"],
                "num_proposals": case_proposal_count,
            }
        )
        write_json(summary_path, case_summaries)

    partial_manifest.replace(proposal_manifest)
    write_json(summary_path, case_summaries)

    print(f"wrote proposal manifest: {proposal_manifest.resolve()}")
    print(f"wrote proposal summary:  {summary_path.resolve()}")
    print(f"num_proposals={len(proposal_rows)}")


if __name__ == "__main__":
    main()
