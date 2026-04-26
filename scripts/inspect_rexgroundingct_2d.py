import argparse
import collections
import gzip
import json
import ssl
import struct
import urllib.parse
import urllib.request
from pathlib import Path


BASE_URL = "https://www.modelscope.cn/api/v1/datasets/clover259/ReXGroundingCT-2d/repo"


def make_ssl_context():
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def fetch_repo_file_text(file_path: str) -> str:
    url = f"{BASE_URL}?Revision=master&FilePath={urllib.parse.quote(file_path, safe='')}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, context=make_ssl_context(), timeout=60) as resp:
        return resp.read().decode("utf-8", errors="replace")


def fetch_nifti_header(file_path: str) -> dict:
    url = f"{BASE_URL}?Revision=master&FilePath={urllib.parse.quote(file_path, safe='')}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, context=make_ssl_context(), timeout=120) as resp:
        with gzip.GzipFile(fileobj=resp) as gz:
            header = gz.read(348)

    dims = struct.unpack("<8h", header[40:56])
    pixdim = struct.unpack("<8f", header[76:108])
    return {
        "ndim": dims[0],
        "shape": list(dims[1 : 1 + dims[0]]),
        "datatype": struct.unpack("<h", header[70:72])[0],
        "bitpix": struct.unpack("<h", header[72:74])[0],
        "pixdim": list(pixdim[1 : 1 + dims[0]]),
        "vox_offset": struct.unpack("<f", header[108:112])[0],
    }


def load_manifest(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def summarize_manifest(rows):
    split_counts = collections.Counter(row["split"] for row in rows)
    unique_images = len({row["image"] for row in rows})
    unique_labels = len({row["label"] for row in rows})
    shared_images = collections.Counter(row["image"] for row in rows)
    shared_images = {k: v for k, v in shared_images.items() if v > 1}

    print(f"rows: {len(rows)}")
    print(f"splits: {dict(split_counts)}")
    print(f"unique_images: {unique_images}")
    print(f"unique_labels: {unique_labels}")
    print(f"shared_images: {len(shared_images)}")
    print(
        f"entity_count_range: ({min(r['entity_count'] for r in rows)}, "
        f"{max(r['entity_count'] for r in rows)})"
    )
    print(
        f"pixels_range: ({min(r['pixels'] for r in rows)}, "
        f"{max(r['pixels'] for r in rows)})"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/rexgroundingct_2d/manifest_2d.jsonl"),
    )
    parser.add_argument(
        "--download-manifest",
        action="store_true",
        help="Download manifest_2d.jsonl from ModelScope to --manifest.",
    )
    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
        help="Manifest row index to inspect remotely.",
    )
    args = parser.parse_args()

    if args.download_manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(fetch_repo_file_text("manifest_2d.jsonl"), encoding="utf-8")
        print(f"downloaded manifest to {args.manifest}")

    rows = load_manifest(args.manifest)
    summarize_manifest(rows)

    sample = rows[args.sample_index]
    print("\nsample:")
    print(json.dumps(sample, ensure_ascii=False, indent=2))

    print("\nremote_image_header:")
    print(json.dumps(fetch_nifti_header(sample["image"]), ensure_ascii=False, indent=2))

    print("\nremote_label_header:")
    print(json.dumps(fetch_nifti_header(sample["label"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
