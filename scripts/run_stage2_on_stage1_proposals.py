import argparse
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.stunet_medim import create_stunet_model


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_json(path: Path):
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def update_progress(
    progress_path: Path | None,
    *,
    current_step: str,
    total_proposals: int,
    processed_proposals: int,
    current_proposal: str | None,
    current_case: str | None,
    step_started_at: float,
):
    if progress_path is None:
        return
    payload = load_json(progress_path)
    now = time.time()
    elapsed = max(now - step_started_at, 1e-6)
    eta = None
    if processed_proposals > 0 and processed_proposals < total_proposals:
        eta = (elapsed / processed_proposals) * (total_proposals - processed_proposals)
    payload["current_step"] = current_step
    payload["last_updated_at"] = now
    payload["current_case"] = current_case
    payload["current_proposal"] = current_proposal
    payload["progress_detail"] = {
        "unit": "proposal",
        "processed": processed_proposals,
        "total": total_proposals,
        "eta_seconds": eta,
        "elapsed_seconds_in_step": elapsed,
    }
    write_json(progress_path, payload)


def clip_and_normalize(image: np.ndarray, lo: float = -1000.0, hi: float = 400.0):
    image = image.astype(np.float32, copy=False)
    image = np.clip(image, lo, hi)
    mean = float(image.mean())
    std = float(image.std())
    image = image - mean
    if std > 0:
        image = image / std
    return image


def crop_volume(volume: np.ndarray, bounds_xyzxyz: list[int]) -> np.ndarray:
    x1, y1, z1, x2, y2, z2 = bounds_xyzxyz
    return volume[x1:x2, y1:y2, z1:z2]


def center_crop_or_pad(volume: np.ndarray, target_xyz: tuple[int, int, int], pad_value: float):
    tx, ty, tz = target_xyz
    out = np.full((tx, ty, tz), pad_value, dtype=volume.dtype)

    sx = min(tx, volume.shape[0])
    sy = min(ty, volume.shape[1])
    sz = min(tz, volume.shape[2])

    src_x1 = max(0, (volume.shape[0] - sx) // 2)
    src_y1 = max(0, (volume.shape[1] - sy) // 2)
    src_z1 = max(0, (volume.shape[2] - sz) // 2)
    src_x2 = src_x1 + sx
    src_y2 = src_y1 + sy
    src_z2 = src_z1 + sz

    dst_x1 = max(0, (tx - sx) // 2)
    dst_y1 = max(0, (ty - sy) // 2)
    dst_z1 = max(0, (tz - sz) // 2)
    dst_x2 = dst_x1 + sx
    dst_y2 = dst_y1 + sy
    dst_z2 = dst_z1 + sz

    out[dst_x1:dst_x2, dst_y1:dst_y2, dst_z1:dst_z2] = volume[src_x1:src_x2, src_y1:src_y2, src_z1:src_z2]
    meta = {
        "src_bounds_xyzxyz": [src_x1, src_y1, src_z1, src_x2, src_y2, src_z2],
        "dst_bounds_xyzxyz": [dst_x1, dst_y1, dst_z1, dst_x2, dst_y2, dst_z2],
        "input_shape_xyz": list(volume.shape),
        "target_shape_xyz": list(target_xyz),
    }
    return out, meta


def unpad_or_uncrop_patch(pred_patch_xyz: np.ndarray, meta: dict) -> np.ndarray:
    input_shape_xyz = tuple(meta["input_shape_xyz"])
    out = np.zeros(input_shape_xyz, dtype=pred_patch_xyz.dtype)

    src_x1, src_y1, src_z1, src_x2, src_y2, src_z2 = meta["src_bounds_xyzxyz"]
    dst_x1, dst_y1, dst_z1, dst_x2, dst_y2, dst_z2 = meta["dst_bounds_xyzxyz"]

    out[src_x1:src_x2, src_y1:src_y2, src_z1:src_z2] = pred_patch_xyz[dst_x1:dst_x2, dst_y1:dst_y2, dst_z1:dst_z2]
    return out


def save_nifti_like(reference_img: nib.Nifti1Image, data_xyz: np.ndarray, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(data_xyz.astype(np.uint8), affine=reference_img.affine, header=reference_img.header.copy())
    img.header.set_data_dtype(np.uint8)
    nib.save(img, str(out_path))


def compute_verifier_signals(mask_zyx: np.ndarray):
    foreground_voxels = int(mask_zyx.sum())
    total_voxels = int(mask_zyx.size)
    foreground_ratio = float(foreground_voxels / total_voxels) if total_voxels > 0 else 0.0

    touches_border = bool(
        mask_zyx[0].any()
        or mask_zyx[-1].any()
        or mask_zyx[:, 0].any()
        or mask_zyx[:, -1].any()
        or mask_zyx[:, :, 0].any()
        or mask_zyx[:, :, -1].any()
    )

    num_components = 0
    largest_component_ratio = 0.0
    if foreground_voxels > 0:
        structure = ndimage.generate_binary_structure(rank=3, connectivity=3)
        labeled, num_components = ndimage.label(mask_zyx.astype(bool), structure=structure)
        component_sizes = np.bincount(labeled.ravel())[1:]
        if len(component_sizes) > 0:
            largest_component_ratio = float(component_sizes.max() / foreground_voxels)

    return {
        "foreground_voxels": foreground_voxels,
        "foreground_ratio": foreground_ratio,
        "touches_border": touches_border,
        "num_components": int(num_components),
        "largest_component_ratio": largest_component_ratio,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--proposal-manifest",
        type=Path,
        default=Path("outputs/stage1_voxtell_proposals/proposal_manifest.jsonl"),
    )
    parser.add_argument("--raw-root", type=Path, default=Path("data/rexgroundingct_2d_repo"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/stage2_stunet_full/best.pt"))
    parser.add_argument("--variant", choices=["STU-Net-S", "STU-Net-B"], default="STU-Net-S")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--patch-x", type=int, default=96)
    parser.add_argument("--patch-y", type=int, default=96)
    parser.add_argument("--patch-z", type=int, default=48)
    parser.add_argument("--limit-proposals", type=int, default=None)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/stage2_on_stage1_proposals"))
    parser.add_argument("--progress-json", type=Path, default=None)
    args = parser.parse_args()

    patch_size_xyz = (args.patch_x, args.patch_y, args.patch_z)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    model = create_stunet_model(variant=args.variant, pretrained_dataset="TotalSegmentator", out_channels=2)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    proposal_rows = load_jsonl(args.proposal_manifest)
    if args.limit_proposals is not None and args.limit_proposals > 0:
        proposal_rows = proposal_rows[: args.limit_proposals]

    args.output_root.mkdir(parents=True, exist_ok=True)
    result_rows = []
    step_started_at = time.time()
    update_progress(
        args.progress_json,
        current_step="stage2_refine",
        total_proposals=len(proposal_rows),
        processed_proposals=0,
        current_proposal=None,
        current_case=None,
        step_started_at=step_started_at,
    )

    for idx, row in enumerate(proposal_rows, start=1):
        update_progress(
            args.progress_json,
            current_step="stage2_refine",
            total_proposals=len(proposal_rows),
            processed_proposals=idx - 1,
            current_proposal=row["proposal_id"],
            current_case=row["source_case_image"],
            step_started_at=step_started_at,
        )
        image_path = args.raw_root / row["source_case_image"]
        image_nifti = nib.load(str(image_path))
        image_xyz = np.asarray(image_nifti.dataobj)

        roi_bbox = row["expanded_bbox_xyzxyz_exclusive"]
        roi_xyz = crop_volume(image_xyz, roi_bbox)
        patch_xyz, patch_meta = center_crop_or_pad(roi_xyz, patch_size_xyz, pad_value=0.0)
        patch_xyz = clip_and_normalize(patch_xyz)
        patch_zyx = np.transpose(patch_xyz, (2, 1, 0))
        x = torch.from_numpy(patch_zyx[None, None, ...].copy()).float().to(device)

        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(x)
            pred_zyx = torch.argmax(logits, dim=1).squeeze(0).detach().cpu().numpy().astype(np.uint8)

        verifier = compute_verifier_signals(pred_zyx)
        pred_patch_xyz = np.transpose(pred_zyx, (2, 1, 0))
        pred_roi_xyz = unpad_or_uncrop_patch(pred_patch_xyz, patch_meta)

        pred_full_xyz = np.zeros_like(image_xyz, dtype=np.uint8)
        x1, y1, z1, x2, y2, z2 = roi_bbox
        pred_full_xyz[x1:x2, y1:y2, z1:z2] = pred_roi_xyz

        case_slug = row["case_slug"]
        out_rel = Path(case_slug) / f"{row['proposal_id']}_stage2_mask.nii.gz"
        out_abs = args.output_root / out_rel
        save_nifti_like(image_nifti, pred_full_xyz, out_abs)

        result_rows.append(
            {
                "proposal_id": row["proposal_id"],
                "source_case_image": row["source_case_image"],
                "prompt": row["prompt"],
                "source_prediction_id": row["source_prediction_id"],
                "source_voxtell_mask_path": row["source_voxtell_mask_path"],
                "proposal_mask_path": row.get("proposal_mask_path"),
                "expanded_bbox_xyzxyz_exclusive": row["expanded_bbox_xyzxyz_exclusive"],
                "stage2_mask_path": str(out_rel).replace("\\", "/"),
                "patch_size_xyz": list(patch_size_xyz),
                "verifier": verifier,
            }
        )
        print(
            f"[{idx}/{len(proposal_rows)}] proposal={row['proposal_id']} "
            f"fg={verifier['foreground_voxels']} border={verifier['touches_border']}"
        )
        update_progress(
            args.progress_json,
            current_step="stage2_refine",
            total_proposals=len(proposal_rows),
            processed_proposals=idx,
            current_proposal=row["proposal_id"],
            current_case=row["source_case_image"],
            step_started_at=step_started_at,
        )

    summary_path = args.output_root / "stage2_result_manifest.jsonl"
    with summary_path.open("w", encoding="utf-8") as f:
        for row in result_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(summary_path.resolve())


if __name__ == "__main__":
    main()
