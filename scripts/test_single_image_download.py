import argparse
import json
import os
import ssl
import time
import urllib.parse
import urllib.request
from pathlib import Path


REMOTE_REPO_BASE = "https://www.modelscope.cn/api/v1/datasets/clover259/ReXGroundingCT-2d/repo"


def format_bytes(num_bytes: int):
    units = ["B", "KiB", "MiB", "GiB"]
    value = float(num_bytes)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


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


def make_ssl_context():
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def write_progress(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file-path", required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--progress-path", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=4 * 1024 * 1024)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()

    url = f"{REMOTE_REPO_BASE}?Revision=master&FilePath={urllib.parse.quote(args.file_path, safe='')}"
    headers = {"User-Agent": "Mozilla/5.0"}
    token = os.environ.get("MODELSCOPE_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, headers=headers)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.output_path.with_suffix(args.output_path.suffix + ".part")

    started_at = time.time()
    downloaded = 0

    with urllib.request.urlopen(req, context=make_ssl_context(), timeout=args.timeout) as resp, tmp_path.open("wb") as f:
        total = resp.headers.get("Content-Length")
        total_bytes = int(total) if total is not None else None

        while True:
            chunk = resp.read(args.chunk_size)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            elapsed = time.time() - started_at
            speed = downloaded / elapsed if elapsed > 0 else 0.0
            eta_seconds = ((total_bytes - downloaded) / speed) if (total_bytes and speed > 0) else None
            payload = {
                "file_path": args.file_path,
                "output_path": str(args.output_path),
                "downloaded_bytes": downloaded,
                "downloaded_human": format_bytes(downloaded),
                "total_bytes": total_bytes,
                "total_human": format_bytes(total_bytes) if total_bytes is not None else None,
                "elapsed_seconds": elapsed,
                "elapsed_human": format_seconds(elapsed),
                "speed_bytes_per_second": speed,
                "speed_human_per_second": f"{format_bytes(int(speed))}/s" if speed > 0 else None,
                "eta_seconds": eta_seconds,
                "eta_human": format_seconds(eta_seconds),
                "done": False,
            }
            write_progress(args.progress_path, payload)
            if total_bytes:
                ratio = downloaded / total_bytes
                print(
                    f"download {ratio * 100:5.1f}% "
                    f"{format_bytes(downloaded)} / {format_bytes(total_bytes)} "
                    f"speed={payload['speed_human_per_second']} eta={payload['eta_human']}"
                )
            else:
                print(
                    f"download {format_bytes(downloaded)} "
                    f"speed={payload['speed_human_per_second']}"
                )

    os.replace(tmp_path, args.output_path)
    elapsed = time.time() - started_at
    final_size = args.output_path.stat().st_size
    payload = {
        "file_path": args.file_path,
        "output_path": str(args.output_path),
        "downloaded_bytes": final_size,
        "downloaded_human": format_bytes(final_size),
        "total_bytes": final_size,
        "total_human": format_bytes(final_size),
        "elapsed_seconds": elapsed,
        "elapsed_human": format_seconds(elapsed),
        "speed_bytes_per_second": final_size / elapsed if elapsed > 0 else 0.0,
        "speed_human_per_second": f"{format_bytes(int(final_size / elapsed))}/s" if elapsed > 0 else None,
        "eta_seconds": 0,
        "eta_human": "0m00s",
        "done": True,
    }
    write_progress(args.progress_path, payload)
    print(f"finished {args.file_path} -> {args.output_path} in {payload['elapsed_human']} ({payload['downloaded_human']})")


if __name__ == "__main__":
    main()
