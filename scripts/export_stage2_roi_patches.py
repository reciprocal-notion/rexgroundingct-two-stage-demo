import argparse
import concurrent.futures
import json
import os
import shutil
import ssl
import threading
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import nibabel as nib
import numpy as np


REMOTE_REPO_BASE = "https://www.modelscope.cn/api/v1/datasets/clover259/ReXGroundingCT-2d/repo"


def render_progress(current: int, total: int, prefix: str = "", width: int = 28):
    total = max(total, 1)
    ratio = min(max(current / total, 0.0), 1.0)
    filled = int(width * ratio)
    bar = "#" * filled + "-" * (width - filled)
    return f"{prefix}[{bar}] {current}/{total} ({ratio * 100:5.1f}%)"


def format_seconds(seconds: float | None):
    if seconds is None:
        return None
    seconds = max(0, int(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h:d}h{m:02d}m{s:02d}s"
    return f"{m:d}m{s:02d}s"


def load_jsonl(path: Path):
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def make_ssl_context():
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def fetch_remote_bytes(file_path: str, retries: int, backoff_seconds: float) -> bytes:
    url = f"{REMOTE_REPO_BASE}?Revision=master&FilePath={urllib.parse.quote(file_path, safe='')}"
    headers = {"User-Agent": "Mozilla/5.0"}
    token = os.environ.get("MODELSCOPE_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    last_error = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, context=make_ssl_context(), timeout=180) as resp:
                return resp.read()
        except Exception as exc:
            last_error = exc
            if attempt == retries:
                break
            time.sleep(backoff_seconds * attempt)
    raise last_error


def compute_roi_bounds(
    bbox_xyzxyz_exclusive: list[int],
    image_shape_xyz: tuple[int, int, int],
    roi_margin_xyz: tuple[int, int, int],
):
    x1, y1, z1, x2, y2, z2 = bbox_xyzxyz_exclusive
    mx, my, mz = roi_margin_xyz
    return [
        max(0, x1 - mx),
        max(0, y1 - my),
        max(0, z1 - mz),
        min(image_shape_xyz[0], x2 + mx),
        min(image_shape_xyz[1], y2 + my),
        min(image_shape_xyz[2], z2 + mz),
    ]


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
    return out


def save_nifti_like(reference_img, data: np.ndarray, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(data, affine=reference_img.affine, header=reference_img.header.copy())
    img.header.set_data_dtype(data.dtype)
    nib.save(img, str(out_path))


def build_grouped_rows(rows: list[dict]):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["image"]].append(row)
    return grouped


def load_completed_images(path: Path):
    completed = set()
    for row in load_jsonl(path):
        source_image = row.get("source_image")
        if source_image:
            completed.add(source_image)
    return completed


def validate_nifti_readable(path: Path):
    image = nib.load(str(path))
    _ = np.asarray(image.dataobj)


def ensure_parent_image_local(image_rel_path: str, raw_root: Path):
    local_path = raw_root / image_rel_path
    if not local_path.exists():
        raise FileNotFoundError(f"missing local image: {local_path}")
    validate_nifti_readable(local_path)
    return local_path, False, 0


def download_parent_image_remote(
    image_rel_path: str,
    temp_root: Path,
    retries: int,
    backoff_seconds: float,
):
    temp_path = temp_root / image_rel_path
    if temp_path.exists():
        return temp_path, True, temp_path.stat().st_size
    temp_path.parent.mkdir(parents=True, exist_ok=True)
    data = fetch_remote_bytes(image_rel_path, retries=retries, backoff_seconds=backoff_seconds)
    tmp_write_path = temp_path.with_suffix(temp_path.suffix + ".part")
    try:
        tmp_write_path.write_bytes(data)
    except FileNotFoundError:
        temp_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_write_path.write_bytes(data)
    os.replace(tmp_write_path, temp_path)
    return temp_path, True, len(data)


def process_image_group(
    image_rel_path: str,
    image_path: Path,
    should_delete: bool,
    group_rows: list[dict],
    component_root: Path,
    output_root: Path,
    roi_margin_xyz: tuple[int, int, int],
    patch_size_xyz: tuple[int, int, int],
):
    image_nifti = nib.load(str(image_path))
    image_data = np.asarray(image_nifti.dataobj)
    image_shape_xyz = tuple(int(v) for v in image_data.shape)

    roi_rows = []
    bytes_written = 0

    for row in group_rows:
        component_mask_path = component_root / row["component_label_path"]
        component_nifti = nib.load(str(component_mask_path))
        component_mask = np.asarray(component_nifti.dataobj).astype(np.uint8)

        roi_bounds = compute_roi_bounds(
            bbox_xyzxyz_exclusive=row["bbox_xyzxyz_exclusive"],
            image_shape_xyz=image_shape_xyz,
            roi_margin_xyz=roi_margin_xyz,
        )
        roi_image = crop_volume(image_data, roi_bounds)
        roi_mask = crop_volume(component_mask, roi_bounds)

        patch_image = center_crop_or_pad(roi_image, patch_size_xyz, pad_value=0.0).astype(np.float32)
        patch_mask = center_crop_or_pad(roi_mask, patch_size_xyz, pad_value=0).astype(np.uint8)

        roi_image_rel = Path("roi_images") / f"{row['component_sample_id']}.nii.gz"
        roi_mask_rel = Path("roi_masks") / f"{row['component_sample_id']}.nii.gz"
        roi_image_abs = output_root / roi_image_rel
        roi_mask_abs = output_root / roi_mask_rel

        save_nifti_like(image_nifti, patch_image, roi_image_abs)
        save_nifti_like(component_nifti, patch_mask, roi_mask_abs)
        bytes_written += roi_image_abs.stat().st_size + roi_mask_abs.stat().st_size

        roi_rows.append(
            {
                "component_sample_id": row["component_sample_id"],
                "parent_sample_id": row["parent_sample_id"],
                "split": row["split"],
                "prompt": row.get("prompt"),
                "source_image": row["image"],
                "source_label": row["label"],
                "source_component_label": row["component_label_path"],
                "roi_image_path": str(roi_image_rel).replace("\\", "/"),
                "roi_mask_path": str(roi_mask_rel).replace("\\", "/"),
                "array_axis_order": "xyz",
                "source_image_shape_xyz": list(image_shape_xyz),
                "bbox_xyzxyz_exclusive": row["bbox_xyzxyz_exclusive"],
                "roi_bbox_xyzxyz_exclusive": roi_bounds,
                "roi_size_xyz": [
                    roi_bounds[3] - roi_bounds[0],
                    roi_bounds[4] - roi_bounds[1],
                    roi_bounds[5] - roi_bounds[2],
                ],
                "patch_size_xyz": list(patch_size_xyz),
                "roi_margin_xyz": list(roi_margin_xyz),
                "voxel_count": row["voxel_count"],
                "component_seed_xyz": row.get("component_seed_xyz"),
                "label_spacing_xyz": row.get("label_spacing_xyz"),
            }
        )

    return {
        "source_image": image_rel_path,
        "image_path": str(image_path),
        "should_delete": should_delete,
        "roi_rows": roi_rows,
        "component_count": len(group_rows),
        "bytes_written": bytes_written,
    }


def cleanup_temp_image(image_path: str, temp_root: Path):
    path = Path(image_path)
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    part_path = path.with_suffix(path.suffix + ".part")
    try:
        part_path.unlink()
    except FileNotFoundError:
        pass


def reset_output_paths(paths: list[Path]):
    for path in paths:
        if path.exists():
            path.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/rexgroundingct_2d_components/components_manifest.jsonl"),
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/rexgroundingct_2d_repo"),
        help="Local root that may contain images_2d/ when --image-source=local.",
    )
    parser.add_argument(
        "--component-root",
        type=Path,
        default=Path("data/rexgroundingct_2d_components"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/rexgroundingct_stage2_roi"),
    )
    parser.add_argument(
        "--output-manifest",
        type=Path,
        default=Path("data/rexgroundingct_stage2_roi/roi_manifest.jsonl"),
    )
    parser.add_argument(
        "--progress-path",
        type=Path,
        default=Path("data/rexgroundingct_stage2_roi/export_progress.json"),
    )
    parser.add_argument(
        "--completed-path",
        type=Path,
        default=Path("data/rexgroundingct_stage2_roi/completed_images.jsonl"),
    )
    parser.add_argument(
        "--temp-root",
        type=Path,
        default=None,
    )
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--limit-components", type=int, default=None)
    parser.add_argument("--limit-images", type=int, default=None)
    parser.add_argument("--image-source", choices=["local", "remote"], default="local")
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--backoff-seconds", type=float, default=3.0)
    parser.add_argument("--roi-margin-xyz", nargs=3, type=int, default=(4, 4, 2))
    parser.add_argument("--patch-size-xyz", nargs=3, type=int, default=(96, 96, 48))
    parser.add_argument("--download-workers", type=int, default=4)
    parser.add_argument("--process-workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--keep-temp-images", action="store_true")
    args = parser.parse_args()
    if args.temp_root is None:
        args.temp_root = args.output_root / "_temp_images"

    rows = load_jsonl(args.manifest)
    if args.split is not None:
        rows = [row for row in rows if row["split"] == args.split]
    if args.limit_components is not None:
        rows = rows[: args.limit_components]

    grouped = build_grouped_rows(rows)
    image_items = list(grouped.items())
    if args.limit_images is not None:
        image_items = image_items[: args.limit_images]

    args.output_root.mkdir(parents=True, exist_ok=True)
    args.temp_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "roi_images").mkdir(parents=True, exist_ok=True)
    (args.output_root / "roi_masks").mkdir(parents=True, exist_ok=True)

    completed_images = load_completed_images(args.completed_path) if (args.resume or args.skip_existing) else set()
    pending_items = []
    skipped_images = 0
    skipped_components = 0
    for image_rel_path, group_rows in image_items:
        if image_rel_path in completed_images:
            skipped_images += 1
            skipped_components += len(group_rows)
            continue
        pending_items.append((image_rel_path, group_rows))

    if not args.resume:
        reset_output_paths([args.output_manifest, args.completed_path, args.progress_path])
        if not args.keep_temp_images and args.temp_root.exists():
            shutil.rmtree(args.temp_root, ignore_errors=True)
            args.temp_root.mkdir(parents=True, exist_ok=True)

    total_images = len(image_items)
    total_components = sum(len(group_rows) for _, group_rows in image_items)
    target_images = len(pending_items)
    target_components = sum(len(group_rows) for _, group_rows in pending_items)

    started_at = time.time()
    processed_images = skipped_images
    processed_components = skipped_components
    total_patch_bytes = 0
    downloaded_bytes = 0
    download_lock = threading.Lock()

    def download_job(image_rel_path: str):
        if args.image_source == "local":
            return ensure_parent_image_local(image_rel_path, raw_root=args.raw_root)
        last_error = None
        for _attempt in range(1, args.retries + 1):
            path, should_delete, size = download_parent_image_remote(
                image_rel_path=image_rel_path,
                temp_root=args.temp_root,
                retries=args.retries,
                backoff_seconds=args.backoff_seconds,
            )
            try:
                validate_nifti_readable(path)
                break
            except (EOFError, OSError) as exc:
                last_error = exc
                cleanup_temp_image(str(path), temp_root=args.temp_root)
                if _attempt == args.retries:
                    raise
                time.sleep(args.backoff_seconds * _attempt)
        else:
            raise last_error if last_error is not None else RuntimeError(f"failed to validate {image_rel_path}")
        with download_lock:
            nonlocal downloaded_bytes
            downloaded_bytes += size
        return path, should_delete, size

    process_futures = {}
    download_futures = {}
    image_iter = iter(pending_items)

    def submit_downloads(executor):
        while len(download_futures) < max(args.download_workers, 1):
            try:
                image_rel_path, group_rows = next(image_iter)
            except StopIteration:
                break
            future = executor.submit(download_job, image_rel_path)
            download_futures[future] = (image_rel_path, group_rows)

    def emit_progress(current_source_image: str | None):
        elapsed = time.time() - started_at
        rate = processed_images / elapsed if elapsed > 0 else 0.0
        remaining_images = total_images - processed_images
        eta_seconds = remaining_images / rate if rate > 0 else None
        payload = {
            "current_image_index": processed_images,
            "total_images": total_images,
            "current_source_image": current_source_image,
            "processed_components": processed_components,
            "total_components_in_scope": total_components,
            "target_images_this_run": target_images,
            "target_components_this_run": target_components,
            "skipped_images": skipped_images,
            "skipped_components": skipped_components,
            "elapsed_seconds": elapsed,
            "elapsed_human": format_seconds(elapsed),
            "images_per_second": rate,
            "eta_seconds": eta_seconds,
            "eta_human": format_seconds(eta_seconds),
            "downloaded_bytes": downloaded_bytes,
            "downloaded_mib": round(downloaded_bytes / 1024 / 1024, 2),
            "patch_bytes_written": total_patch_bytes,
            "patch_mib_written": round(total_patch_bytes / 1024 / 1024, 2),
            "inflight_downloads": len(download_futures),
            "inflight_processes": len(process_futures),
            "output_manifest": str(args.output_manifest),
            "completed_path": str(args.completed_path),
        }
        write_json(args.progress_path, payload)
        print(
            f"{render_progress(processed_images, total_images, prefix='roi      ')} "
            f"{Path(current_source_image).name if current_source_image else '-'}: "
            f"done={processed_components}/{total_components}, "
            f"dl={round(downloaded_bytes / 1024 / 1024, 2)} MiB, "
            f"patch={round(total_patch_bytes / 1024 / 1024, 2)} MiB, "
            f"eta={payload['eta_human']}"
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(args.download_workers, 1)) as download_executor, concurrent.futures.ThreadPoolExecutor(
        max_workers=max(args.process_workers, 1)
    ) as process_executor:
        submit_downloads(download_executor)

        while download_futures or process_futures:
            if download_futures:
                done_downloads, _ = concurrent.futures.wait(
                    list(download_futures.keys()),
                    timeout=0.2,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
            else:
                done_downloads = set()

            for future in done_downloads:
                image_rel_path, group_rows = download_futures.pop(future)
                image_path, should_delete, _download_size = future.result()
                proc_future = process_executor.submit(
                    process_image_group,
                    image_rel_path=image_rel_path,
                    image_path=image_path,
                    should_delete=should_delete,
                    group_rows=group_rows,
                    component_root=args.component_root,
                    output_root=args.output_root,
                    roi_margin_xyz=tuple(args.roi_margin_xyz),
                    patch_size_xyz=tuple(args.patch_size_xyz),
                )
                process_futures[proc_future] = image_rel_path
                submit_downloads(download_executor)

            if process_futures:
                done_processes, _ = concurrent.futures.wait(
                    list(process_futures.keys()),
                    timeout=0.2,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
            else:
                done_processes = set()

            for future in done_processes:
                image_rel_path = process_futures.pop(future)
                try:
                    result = future.result()
                except (EOFError, OSError) as exc:
                    if args.image_source == "remote":
                        cleanup_temp_image(str(args.temp_root / image_rel_path), temp_root=args.temp_root)
                        retry_future = download_executor.submit(download_job, image_rel_path)
                        original_rows = grouped[image_rel_path]
                        download_futures[retry_future] = (image_rel_path, original_rows)
                        print(f"retry process for {Path(image_rel_path).name} after read error: {exc}")
                        continue
                    raise
                append_jsonl(args.output_manifest, result["roi_rows"])
                append_jsonl(
                    args.completed_path,
                    [
                        {
                            "source_image": result["source_image"],
                            "component_count": result["component_count"],
                            "completed_at": datetime.now().isoformat(timespec="seconds"),
                        }
                    ],
                )
                processed_images += 1
                processed_components += result["component_count"]
                total_patch_bytes += result["bytes_written"]
                if result["should_delete"] and not args.keep_temp_images:
                    cleanup_temp_image(result["image_path"], temp_root=args.temp_root)
                emit_progress(result["source_image"])

    final_elapsed = time.time() - started_at
    final_progress = {
        "done": True,
        "current_image_index": processed_images,
        "total_images": total_images,
        "processed_components": processed_components,
        "total_components_in_scope": total_components,
        "target_images_this_run": target_images,
        "target_components_this_run": target_components,
        "skipped_images": skipped_images,
        "skipped_components": skipped_components,
        "elapsed_seconds": final_elapsed,
        "elapsed_human": format_seconds(final_elapsed),
        "downloaded_bytes": downloaded_bytes,
        "downloaded_mib": round(downloaded_bytes / 1024 / 1024, 2),
        "patch_bytes_written": total_patch_bytes,
        "patch_mib_written": round(total_patch_bytes / 1024 / 1024, 2),
        "output_manifest": str(args.output_manifest),
        "completed_path": str(args.completed_path),
    }
    write_json(args.progress_path, final_progress)

    if not args.keep_temp_images and args.temp_root.exists():
        shutil.rmtree(args.temp_root, ignore_errors=True)

    print(f"\nWrote/updated ROI rows in {args.output_manifest}")
    print(f"Completed images file: {args.completed_path}")
    print(f"Downloaded image bytes: {round(downloaded_bytes / 1024 / 1024, 2)} MiB")
    print(f"Total ROI patch size written this run: {round(total_patch_bytes / 1024 / 1024, 2)} MiB")


if __name__ == "__main__":
    main()
