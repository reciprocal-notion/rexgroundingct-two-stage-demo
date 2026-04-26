import argparse
import concurrent.futures
import gzip
import json
import math
import time
from pathlib import Path

import cc3d
import nibabel as nib
import numpy as np


def render_progress(current: int, total: int, prefix: str = "", width: int = 28):
    total = max(total, 1)
    ratio = min(max(current / total, 0.0), 1.0)
    filled = int(width * ratio)
    bar = "#" * filled + "-" * (width - filled)
    return f"{prefix}[{bar}] {current}/{total} ({ratio * 100:5.1f}%)"


def format_seconds(seconds: float):
    seconds = max(0, int(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h:d}h{m:02d}m{s:02d}s"
    return f"{m:d}m{s:02d}s"


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_mask_like(reference_img, mask: np.ndarray, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = mask.astype(np.uint8)
    img = nib.Nifti1Image(data, affine=reference_img.affine, header=reference_img.header.copy())
    img.header.set_data_dtype(np.uint8)
    nib.save(img, str(out_path))


def process_parent(sample, data_root: str, output_root: str, connectivity: int):
    label_path = Path(data_root) / sample["label"]
    img = nib.load(str(label_path))
    mask = np.asarray(img.dataobj) > 0
    labeled = cc3d.connected_components(mask.astype(np.uint8), connectivity=connectivity)
    component_count = int(labeled.max())

    component_rows = []
    bytes_written = 0

    for component_value in range(1, component_count + 1):
        component_mask = labeled == component_value
        coords = np.argwhere(component_mask)
        if coords.size == 0:
            continue

        mins = coords.min(axis=0)
        maxs_exclusive = coords.max(axis=0) + 1
        bbox = mins.tolist() + maxs_exclusive.tolist()
        bbox_size = (maxs_exclusive - mins).tolist()
        voxel_count = int(coords.shape[0])
        seed_xyz = coords[0].tolist()

        component_rel_path = Path("component_labels") / f"{sample['id']}_comp_{len(component_rows):03d}.nii.gz"
        component_abs_path = Path(output_root) / component_rel_path
        save_mask_like(img, component_mask, component_abs_path)
        bytes_written += component_abs_path.stat().st_size

        component_rows.append(
            {
                "component_sample_id": f"{sample['id']}_comp_{len(component_rows):03d}",
                "parent_sample_id": sample["id"],
                "split": sample["split"],
                "image": sample["image"],
                "label": sample["label"],
                "component_label_path": str(component_rel_path).replace("\\", "/"),
                "source_case_name": sample.get("source_case_name"),
                "source_finding_key": sample.get("source_finding_key"),
                "component_id": len(component_rows),
                "prompt": sample.get("prompt"),
                "array_axis_order": "xyz",
                "array_shape_xyz": list(mask.shape),
                "bbox_xyzxyz_exclusive": bbox,
                "bbox_size_xyz": bbox_size,
                "bbox_volume_voxels": int(bbox_size[0] * bbox_size[1] * bbox_size[2]),
                "voxel_count": voxel_count,
                "component_seed_xyz": seed_xyz,
                "label_spacing_xyz": [float(v) for v in img.header.get_zooms()[: mask.ndim]],
            }
        )

    return {
        "sample_id": sample["id"],
        "component_rows": component_rows,
        "component_count": len(component_rows),
        "bytes_written": bytes_written,
    }


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/rexgroundingct_2d/manifest_2d.jsonl"),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/rexgroundingct_2d_repo"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/rexgroundingct_2d_components"),
    )
    parser.add_argument(
        "--output-manifest",
        type=Path,
        default=Path("data/rexgroundingct_2d_components/components_manifest.jsonl"),
    )
    parser.add_argument(
        "--progress-path",
        type=Path,
        default=Path("data/rexgroundingct_2d_components/components_manifest_progress.json"),
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--connectivity", type=int, choices=[6, 26], default=26)
    args = parser.parse_args()

    manifest_rows = load_jsonl(args.manifest)
    if args.limit is not None:
        manifest_rows = manifest_rows[: args.limit]

    started_at = time.time()
    all_component_rows = []
    total_bytes = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        futures = [
            ex.submit(
                process_parent,
                sample,
                str(args.data_root),
                str(args.output_root),
                args.connectivity,
            )
            for sample in manifest_rows
        ]

        for idx, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            result = future.result()
            all_component_rows.extend(result["component_rows"])
            total_bytes += result["bytes_written"]

            elapsed = time.time() - started_at
            rate = idx / elapsed if elapsed > 0 else 0.0
            eta_seconds = (len(manifest_rows) - idx) / rate if rate > 0 else None
            progress = {
                "current_index": idx,
                "total_samples": len(manifest_rows),
                "current_sample_id": result["sample_id"],
                "elapsed_seconds": elapsed,
                "elapsed_human": format_seconds(elapsed),
                "eta_seconds": eta_seconds,
                "eta_human": format_seconds(eta_seconds) if eta_seconds is not None else None,
                "component_rows_written_in_memory": len(all_component_rows),
                "bytes_written": total_bytes,
                "bytes_written_mib": round(total_bytes / 1024 / 1024, 2),
                "output_manifest": str(args.output_manifest),
            }
            args.progress_path.parent.mkdir(parents=True, exist_ok=True)
            args.progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
            print(
                f"{render_progress(idx, len(manifest_rows), prefix='export   ')} "
                f"{result['sample_id']}: comps={result['component_count']}, "
                f"elapsed={format_seconds(elapsed)}, eta={progress['eta_human']}"
            )

    write_jsonl(args.output_manifest, all_component_rows)

    final_progress = {
        "done": True,
        "current_index": len(manifest_rows),
        "total_samples": len(manifest_rows),
        "elapsed_seconds": time.time() - started_at,
        "elapsed_human": format_seconds(time.time() - started_at),
        "component_rows_written": len(all_component_rows),
        "bytes_written": total_bytes,
        "bytes_written_mib": round(total_bytes / 1024 / 1024, 2),
        "output_manifest": str(args.output_manifest),
    }
    args.progress_path.write_text(json.dumps(final_progress, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nWrote {len(all_component_rows)} component rows to {args.output_manifest}")
    print(f"Wrote component masks under {args.output_root}")
    print(f"Total component mask size: {round(total_bytes / 1024 / 1024, 2)} MiB")


if __name__ == "__main__":
    main()
