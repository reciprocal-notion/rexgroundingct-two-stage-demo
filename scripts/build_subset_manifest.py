import argparse
import json
import ssl
import urllib.parse
import urllib.request
import os
from pathlib import Path


DATASET_PATH = "clover259/ReXGroundingCT-2d"
BASE = "https://www.modelscope.cn/api/v1/datasets"


def fetch(url: str, retries=3):
    headers = {"User-Agent": "Mozilla/5.0"}
    token = os.environ.get("MODELSCOPE_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, context=ctx, timeout=60) as resp:
                return resp.read()
        except Exception as e:
            if attempt == retries - 1:
                raise
            import time
            time.sleep(2)


def list_dataset_files():
    url = f"{BASE}/{DATASET_PATH}/repo/tree?Revision=master&Root="
    data = fetch(url)
    content = json.loads(data)

    files = []
    if "data" in content:
        for item in content["data"]:
            if item.get("Type") == "file" and item.get("Name", "").endswith(".nii.gz"):
                files.append(item["Path"])

    return files


def build_manifest(output_path: Path, limit: int = None):
    print("Fetching dataset file list from ModelScope...")

    try:
        files = list_dataset_files()
    except Exception as e:
        print(f"Error fetching from ModelScope: {e}")
        print("Creating sample manifest with placeholder paths...")
        files = []

    manifest_items = []
    for i, file_path in enumerate(files):
        if limit and i >= limit:
            break

        manifest_items.append({
            "id": f"sample_{i+1:03d}",
            "image": file_path,
            "prompt": "lung lesion",
            "split": "test",
            "entity_count": 1,
        })

    if not manifest_items:
        print("No files found. Creating empty manifest.")
        manifest_items = []

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for item in manifest_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Manifest written: {output_path}")
    print(f"  Total entries: {len(manifest_items)}")
    return manifest_items


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build manifest file for CT dataset")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/rexgroundingct_stage1_subset/manifest_stage1_subset_50images.jsonl"),
    )
    parser.add_argument("--limit", type=int, default=50, help="Number of images to include")
    args = parser.parse_args()

    build_manifest(args.output, args.limit)