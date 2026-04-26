import argparse
import concurrent.futures
import json
import os
import ssl
import time
import urllib.parse
import urllib.request
from pathlib import Path


REMOTE_REPO_BASE = "https://www.modelscope.cn/api/v1/datasets/clover259/ReXGroundingCT-2d/repo"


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


def fetch_remote_bytes(file_path: str, retries: int, backoff_seconds: float) -> bytes:
    url = f"{REMOTE_REPO_BASE}?Revision=master&FilePath={urllib.parse.quote(file_path, safe='')}"
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            headers = {"User-Agent": "Mozilla/5.0"}
            token = os.environ.get("MODELSCOPE_TOKEN")
            if token:
                headers["Authorization"] = f"Bearer {token}"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, context=make_ssl_context(), timeout=180) as resp:
                return resp.read()
        except Exception as exc:
            last_error = exc
            if attempt == retries:
                break
            sleep_s = backoff_seconds * attempt
            print(f"retry {attempt}/{retries - 1} for {file_path} after error: {exc}")
            time.sleep(sleep_s)
    raise last_error


def load_manifest(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/rexgroundingct_2d/manifest_2d.jsonl"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/rexgroundingct_2d_repo"),
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip files already present locally.",
    )
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--backoff-seconds", type=float, default=3.0)
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Number of concurrent download workers.",
    )
    args = parser.parse_args()

    rows = load_manifest(args.manifest)
    label_paths = []
    seen = set()
    for row in rows[: args.limit] if args.limit is not None else rows:
        label_path = row["label"]
        if label_path not in seen:
            seen.add(label_path)
            label_paths.append(label_path)

    total = len(label_paths)
    downloaded = 0
    skipped = 0
    total_bytes = 0

    if args.max_workers <= 1:
        for idx, label_path in enumerate(label_paths, start=1):
            out_path = args.output_root / label_path
            out_path.parent.mkdir(parents=True, exist_ok=True)

            if args.skip_existing and out_path.exists():
                skipped += 1
                print(f"{render_progress(idx, total, prefix='download ')} skip {label_path}")
                continue

            data = fetch_remote_bytes(
                label_path,
                retries=args.retries,
                backoff_seconds=args.backoff_seconds,
            )
            out_path.write_bytes(data)
            downloaded += 1
            total_bytes += len(data)
            print(
                f"{render_progress(idx, total, prefix='download ')} "
                f"saved {label_path} ({len(data) / 1024:.1f} KiB)"
            )
    else:
        completed = 0

        def task(label_path: str):
            out_path = args.output_root / label_path
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if args.skip_existing and out_path.exists():
                return ("skip", label_path, 0)
            data = fetch_remote_bytes(
                label_path,
                retries=args.retries,
                backoff_seconds=args.backoff_seconds,
            )
            out_path.write_bytes(data)
            return ("saved", label_path, len(data))

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as ex:
            futures = {ex.submit(task, label_path): label_path for label_path in label_paths}
            for future in concurrent.futures.as_completed(futures):
                completed += 1
                status, label_path, size = future.result()
                if status == "skip":
                    skipped += 1
                    print(f"{render_progress(completed, total, prefix='download ')} skip {label_path}")
                else:
                    downloaded += 1
                    total_bytes += size
                    print(
                        f"{render_progress(completed, total, prefix='download ')} "
                        f"saved {label_path} ({size / 1024:.1f} KiB)"
                    )

    print(
        f"\ndownloaded={downloaded}, skipped={skipped}, "
        f"total_bytes={total_bytes}, total_mib={total_bytes / 1024 / 1024:.2f}"
    )


if __name__ == "__main__":
    main()
