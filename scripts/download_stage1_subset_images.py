import argparse
import json
import os
import ssl
import time
import urllib.parse
import urllib.request
from pathlib import Path


REMOTE_REPO_BASE = "https://www.modelscope.cn/api/v1/datasets/clover259/ReXGroundingCT-2d/repo"


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def make_ssl_context():
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def render_progress(current: int, total: int, prefix: str = "", width: int = 28):
    total = max(total, 1)
    ratio = min(max(current / total, 0.0), 1.0)
    filled = int(width * ratio)
    bar = "#" * filled + "-" * (width - filled)
    return f"{prefix}[{bar}] {current}/{total} ({ratio * 100:5.1f}%)"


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
            with urllib.request.urlopen(req, context=make_ssl_context(), timeout=240) as resp:
                return resp.read()
        except Exception as exc:
            last_error = exc
            if attempt == retries:
                break
            time.sleep(backoff_seconds * attempt)
    raise last_error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/rexgroundingct_stage1_subset/manifest_stage1_subset_50images.jsonl"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/rexgroundingct_2d_repo"),
    )
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--backoff-seconds", type=float, default=3.0)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--limit-images",
        type=int,
        default=None,
        help="Optional cap on number of unique images to download from the subset manifest.",
    )
    args = parser.parse_args()

    rows = load_jsonl(args.manifest)
    image_paths = []
    seen = set()
    for row in rows:
        image_path = row["image"]
        if image_path not in seen:
            seen.add(image_path)
            image_paths.append(image_path)

    if args.limit_images is not None:
        image_paths = image_paths[: args.limit_images]

    downloaded = 0
    skipped = 0
    total_bytes = 0
    total = len(image_paths)

    for idx, image_path in enumerate(image_paths, start=1):
        out_path = args.output_root / image_path
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if args.skip_existing and out_path.exists():
            skipped += 1
            print(f"{render_progress(idx, total, prefix='download ')} skip {image_path}")
            continue

        data = fetch_remote_bytes(
            image_path,
            retries=args.retries,
            backoff_seconds=args.backoff_seconds,
        )
        out_path.write_bytes(data)
        downloaded += 1
        total_bytes += len(data)
        print(
            f"{render_progress(idx, total, prefix='download ')} "
            f"saved {image_path} ({len(data) / 1024 / 1024:.2f} MiB)"
        )

    print(
        f"\ndownloaded={downloaded}, skipped={skipped}, "
        f"total_bytes={total_bytes}, total_mib={total_bytes / 1024 / 1024:.2f}"
    )


if __name__ == "__main__":
    main()
