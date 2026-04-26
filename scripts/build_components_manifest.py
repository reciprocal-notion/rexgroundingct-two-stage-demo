import argparse
import concurrent.futures
import gzip
import json
import os
import ssl
import struct
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

try:
    import cc3d  # type: ignore
except Exception:
    cc3d = None

try:
    import nibabel as nib  # type: ignore
except Exception:
    nib = None

try:
    from scipy import ndimage  # type: ignore
except Exception:
    ndimage = None


REMOTE_REPO_BASE = "https://www.modelscope.cn/api/v1/datasets/clover259/ReXGroundingCT-2d/repo"


NIFTI_DTYPES = {
    2: np.uint8,
    4: np.int16,
    8: np.int32,
    16: np.float32,
    64: np.float64,
    256: np.int8,
    512: np.uint16,
    768: np.uint32,
}


def render_progress(current: int, total: int, prefix: str = "", width: int = 28):
    total = max(total, 1)
    ratio = min(max(current / total, 0.0), 1.0)
    filled = int(width * ratio)
    bar = "#" * filled + "-" * (width - filled)
    return f"{prefix}[{bar}] {current}/{total} ({ratio * 100:5.1f}%)"


def make_ssl_context():
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def fetch_remote_bytes(file_path: str) -> bytes:
    url = f"{REMOTE_REPO_BASE}?Revision=master&FilePath={urllib.parse.quote(file_path, safe='')}"
    headers = {"User-Agent": "Mozilla/5.0"}
    token = os.environ.get("MODELSCOPE_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, context=make_ssl_context(), timeout=180) as resp:
        return resp.read()


def load_manifest(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_nifti_array(path_or_repo_file: str, source: str):
    if source == "local" and nib is not None:
        img = nib.load(path_or_repo_file)
        array = np.asarray(img.dataobj)
        return {
            "array": array,
            "shape": list(array.shape),
            "datatype_code": None,
            "dtype": str(array.dtype),
            "spacing": [float(v) for v in img.header.get_zooms()[: array.ndim]],
            "axis_order": "xyz",
        }

    if source == "local":
        raw = Path(path_or_repo_file).read_bytes()
    else:
        raw = fetch_remote_bytes(path_or_repo_file)

    payload = gzip.decompress(raw) if path_or_repo_file.endswith(".gz") else raw
    header = payload[:348]

    sizeof_hdr = struct.unpack("<I", header[:4])[0]
    if sizeof_hdr != 348:
        raise ValueError(f"Unexpected NIfTI header size: {sizeof_hdr}")

    dims = struct.unpack("<8h", header[40:56])
    ndim = dims[0]
    shape = tuple(int(v) for v in dims[1 : 1 + ndim])
    datatype = struct.unpack("<h", header[70:72])[0]
    pixdim = struct.unpack("<8f", header[76:108])
    vox_offset = int(struct.unpack("<f", header[108:112])[0])

    dtype = NIFTI_DTYPES.get(datatype)
    if dtype is None:
        raise ValueError(f"Unsupported NIfTI datatype code: {datatype}")

    itemsize = np.dtype(dtype).itemsize
    expected_values = int(np.prod(shape))
    start = vox_offset
    end = start + expected_values * itemsize
    array = np.frombuffer(payload[start:end], dtype=dtype, count=expected_values)
    array = array.reshape(shape, order="F")

    return {
        "array": array,
        "shape": list(shape),
        "datatype_code": datatype,
        "dtype": str(np.dtype(dtype)),
        "spacing": [float(v) for v in pixdim[1 : 1 + ndim]],
        "axis_order": "xyz",
    }


def neighbor_offsets(connectivity: int):
    if connectivity == 6:
        return [
            (-1, 0, 0),
            (1, 0, 0),
            (0, -1, 0),
            (0, 1, 0),
            (0, 0, -1),
            (0, 0, 1),
        ]
    if connectivity == 26:
        return [
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            if not (dx == 0 and dy == 0 and dz == 0)
        ]
    raise ValueError("connectivity must be 6 or 26")


def compute_components_cc3d(mask: np.ndarray, connectivity: int):
    cc_conn = 6 if connectivity == 6 else 26
    labeled = cc3d.connected_components(mask.astype(np.uint8), connectivity=cc_conn)
    components = []
    for component_value in range(1, int(labeled.max()) + 1):
        coords = np.argwhere(labeled == component_value)
        if coords.size:
            components.append(coords)
    return components


def compute_components_scipy(mask: np.ndarray, connectivity: int):
    nd_conn = 1 if connectivity == 6 else 3
    structure = ndimage.generate_binary_structure(rank=3, connectivity=nd_conn)
    labeled, num_components = ndimage.label(mask, structure=structure)
    components = []
    for component_value in range(1, int(num_components) + 1):
        coords = np.argwhere(labeled == component_value)
        if coords.size:
            components.append(coords)
    return components


def compute_components(mask: np.ndarray, connectivity: int):
    if cc3d is not None:
        return compute_components_cc3d(mask, connectivity), "cc3d"
    if ndimage is not None:
        return compute_components_scipy(mask, connectivity), "scipy"

    coords = np.argwhere(mask)
    remaining = {tuple(int(v) for v in coord) for coord in coords}
    offsets = neighbor_offsets(connectivity)
    components = []

    while remaining:
        seed = remaining.pop()
        stack = [seed]
        component = [seed]

        while stack:
            x, y, z = stack.pop()
            for dx, dy, dz in offsets:
                nxt = (x + dx, y + dy, z + dz)
                if nxt in remaining:
                    remaining.remove(nxt)
                    stack.append(nxt)
                    component.append(nxt)

        components.append(np.asarray(component, dtype=np.int32))

    return components, "python"


def build_component_rows(sample, mask_data, connectivity: int, min_component_voxels: int):
    mask = mask_data["array"] > 0
    components, component_backend = compute_components(mask, connectivity)
    raw_num_components = len(components)
    component_rows = []

    for coords in components:
        voxel_count = int(coords.shape[0])
        if voxel_count < min_component_voxels:
            continue

        mins = coords.min(axis=0)
        maxs_exclusive = coords.max(axis=0) + 1
        bbox_size = (maxs_exclusive - mins).tolist()
        center_xyz = ((mins + maxs_exclusive - 1) / 2.0).tolist()
        margin_xyz = [0, 0, 0]
        roi_bbox_margined = mins.tolist() + maxs_exclusive.tolist()

        component_rows.append(
            {
                "component_sample_id": f"{sample['id']}_comp_{len(component_rows):03d}",
                "parent_sample_id": sample["id"],
                "split": sample["split"],
                "image": sample["image"],
                "label": sample["label"],
                "source_case_name": sample.get("source_case_name"),
                "source_finding_key": sample.get("source_finding_key"),
                "component_id": len(component_rows),
                "num_components_in_parent_after_filter": None,
                "prompt": sample.get("prompt"),
                "component_backend": component_backend,
                "array_axis_order": mask_data["axis_order"],
                "array_shape_xyz": mask_data["shape"],
                "bbox_xyzxyz_exclusive": mins.tolist() + maxs_exclusive.tolist(),
                "bbox_size_xyz": bbox_size,
                "center_xyz": center_xyz,
                "roi_margin_xyz": margin_xyz,
                "roi_bbox_xyzxyz_exclusive": roi_bbox_margined,
                "bbox_volume_voxels": int(bbox_size[0] * bbox_size[1] * bbox_size[2]),
                "voxel_count": voxel_count,
                "label_spacing_xyz": mask_data["spacing"],
                "label_dtype": mask_data["dtype"],
            }
        )

    for row in component_rows:
        row["num_components_in_parent_after_filter"] = len(component_rows)

    return component_rows, raw_num_components


def process_sample(sample, source: str, data_root: str, connectivity: int, min_component_voxels: int, roi_margin_xyz):
    label_path = sample["label"]
    label_source = str(Path(data_root) / label_path) if source == "local" else label_path
    mask_data = load_nifti_array(label_source, source=source)
    component_rows, raw_num_components = build_component_rows(
        sample=sample,
        mask_data=mask_data,
        connectivity=connectivity,
        min_component_voxels=min_component_voxels,
    )
    for row in component_rows:
        mins = row["bbox_xyzxyz_exclusive"][:3]
        maxs = row["bbox_xyzxyz_exclusive"][3:]
        shape = row["array_shape_xyz"]
        margin = list(roi_margin_xyz)
        margined_mins = [max(0, mins[i] - margin[i]) for i in range(3)]
        margined_maxs = [min(shape[i], maxs[i] + margin[i]) for i in range(3)]
        row["roi_margin_xyz"] = margin
        row["roi_bbox_xyzxyz_exclusive"] = margined_mins + margined_maxs

    parent_summary = {
        "parent_sample_id": sample["id"],
        "raw_num_components": raw_num_components,
        "kept_num_components": len(component_rows),
    }
    return sample["id"], component_rows, parent_summary


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def format_seconds(seconds: float):
    seconds = max(0, int(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h:d}h{m:02d}m{s:02d}s"
    return f"{m:d}m{s:02d}s"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/rexgroundingct_2d/manifest_2d.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/rexgroundingct_2d/components_manifest.jsonl"),
    )
    parser.add_argument(
        "--source",
        choices=["remote", "local"],
        default="remote",
        help="Load label files from ModelScope remotely or from local filesystem.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("."),
        help="Used only when --source=local. Repository-relative root containing labels_2d/.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N rows.")
    parser.add_argument(
        "--connectivity",
        type=int,
        choices=[6, 26],
        default=26,
        help="3D connected-component connectivity.",
    )
    parser.add_argument(
        "--min-component-voxels",
        type=int,
        default=1,
        help="Drop components smaller than this threshold.",
    )
    parser.add_argument(
        "--roi-margin-xyz",
        type=int,
        nargs=3,
        default=[0, 0, 0],
        metavar=("MX", "MY", "MZ"),
        help="Margin metadata to store for future ROI cropping. Does not crop volumes here.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-sample progress output.",
    )
    parser.add_argument(
        "--progress-path",
        type=Path,
        default=None,
        help="Write per-sample progress state to this JSON file.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Number of local worker threads. Only useful with --source=local.",
    )
    args = parser.parse_args()

    manifest_rows = load_manifest(args.manifest)
    if args.limit is not None:
        manifest_rows = manifest_rows[: args.limit]

    all_component_rows = []
    parent_summaries = []
    started_at = time.time()
    progress_path = args.progress_path or args.output.with_name(args.output.stem + "_progress.json")

    if args.max_workers > 1 and args.source == "local":
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as ex:
            futures = [
                ex.submit(
                    process_sample,
                    sample,
                    args.source,
                    str(args.data_root),
                    args.connectivity,
                    args.min_component_voxels,
                    list(args.roi_margin_xyz),
                )
                for sample in manifest_rows
            ]
            for idx, future in enumerate(concurrent.futures.as_completed(futures), start=1):
                sample_id, component_rows, parent_summary = future.result()
                all_component_rows.extend(component_rows)
                parent_summaries.append(parent_summary)
                elapsed = time.time() - started_at
                rate = idx / elapsed if elapsed > 0 else 0.0
                eta_seconds = (len(manifest_rows) - idx) / rate if rate > 0 else None
                progress_payload = {
                    "current_index": idx,
                    "total_samples": len(manifest_rows),
                    "current_sample_id": sample_id,
                    "elapsed_seconds": elapsed,
                    "elapsed_human": format_seconds(elapsed),
                    "samples_per_second": rate,
                    "eta_seconds": eta_seconds,
                    "eta_human": format_seconds(eta_seconds) if eta_seconds is not None else None,
                    "components_written_in_memory": len(all_component_rows),
                    "parents_processed": len(parent_summaries),
                    "output_path": str(args.output),
                    "max_workers": args.max_workers,
                }
                progress_path.write_text(
                    json.dumps(progress_payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                if not args.quiet:
                    print(
                        f"{render_progress(idx, len(manifest_rows), prefix='build    ')} "
                        f"{sample_id}: kept={len(component_rows)}, "
                        f"elapsed={format_seconds(elapsed)}, eta={progress_payload['eta_human']}"
                    )
    else:
        for idx, sample in enumerate(manifest_rows, start=1):
            sample_id, component_rows, parent_summary = process_sample(
                sample,
                args.source,
                str(args.data_root),
                args.connectivity,
                args.min_component_voxels,
                list(args.roi_margin_xyz),
            )
            all_component_rows.extend(component_rows)
            parent_summaries.append(parent_summary)
            elapsed = time.time() - started_at
            rate = idx / elapsed if elapsed > 0 else 0.0
            eta_seconds = (len(manifest_rows) - idx) / rate if rate > 0 else None
            progress_payload = {
                "current_index": idx,
                "total_samples": len(manifest_rows),
                "current_sample_id": sample_id,
                "elapsed_seconds": elapsed,
                "elapsed_human": format_seconds(elapsed),
                "samples_per_second": rate,
                "eta_seconds": eta_seconds,
                "eta_human": format_seconds(eta_seconds) if eta_seconds is not None else None,
                "components_written_in_memory": len(all_component_rows),
                "parents_processed": len(parent_summaries),
                "output_path": str(args.output),
                "max_workers": args.max_workers,
            }
            progress_path.write_text(
                json.dumps(progress_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            if not args.quiet:
                print(
                    f"{render_progress(idx, len(manifest_rows), prefix='build    ')} "
                    f"{sample_id}: kept={len(component_rows)}, "
                    f"elapsed={format_seconds(elapsed)}, eta={progress_payload['eta_human']}"
                )

    write_jsonl(args.output, all_component_rows)

    summary_path = args.output.with_name(args.output.stem + "_parents_summary.jsonl")
    write_jsonl(summary_path, parent_summaries)
    final_progress = {
        "current_index": len(manifest_rows),
        "total_samples": len(manifest_rows),
        "done": True,
        "elapsed_seconds": time.time() - started_at,
        "elapsed_human": format_seconds(time.time() - started_at),
        "components_written": len(all_component_rows),
        "parents_processed": len(parent_summaries),
        "output_path": str(args.output),
        "summary_path": str(summary_path),
    }
    progress_path.write_text(
        json.dumps(final_progress, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\nWrote {len(all_component_rows)} component rows to {args.output}")
    print(f"Wrote parent summaries to {summary_path}")
    print(f"Wrote progress state to {progress_path}")


if __name__ == "__main__":
    main()
