import argparse
import fnmatch
import os
import shutil
import time
import zipfile
from pathlib import Path

from modelscope.hub.api import HubApi
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IGNORE_PATTERNS = [
    ".modelscope_upload.env",
    ".git/**",
    "upload/**",
    "__pycache__/**",
    "*/__pycache__/**",
    "*.pyc",
    "tmp/**",
]
LITE_IGNORE_PATTERNS = [
    "data/modelscope_models/**",
    "data/rexgroundingct_2d_repo/**",
    "outputs/stage2_stunet_full/epoch_*.pt",
]


def read_local_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}

    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def parse_args() -> argparse.Namespace:
    local_env = read_local_env_file(PROJECT_ROOT / ".modelscope_upload.env")
    parser = argparse.ArgumentParser(
        description="Upload this project folder to a ModelScope dataset repo."
    )
    parser.add_argument(
        "--repo-id",
        default=os.getenv("MODELSCOPE_REPO_ID")
        or local_env.get("MODELSCOPE_REPO_ID")
        or "clover259/demo",
        help="ModelScope repo id, for example clover259/demo.",
    )
    parser.add_argument(
        "--folder",
        default=os.getenv("MODELSCOPE_FOLDER", str(PROJECT_ROOT)),
        help="Local folder to upload. Defaults to the project root.",
    )
    parser.add_argument(
        "--path-in-repo",
        default=os.getenv("MODELSCOPE_PATH_IN_REPO", ""),
        help="Optional destination subfolder inside the repo.",
    )
    parser.add_argument(
        "--revision",
        default=os.getenv("MODELSCOPE_REVISION", "master"),
        help="Target branch or revision.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.getenv("MODELSCOPE_MAX_WORKERS", "8")),
        help="Concurrent upload workers.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=int(os.getenv("MODELSCOPE_UPLOAD_RETRIES", "5")),
        help="Retry count for transient upload failures.",
    )
    parser.add_argument(
        "--retry-wait",
        type=int,
        default=int(os.getenv("MODELSCOPE_UPLOAD_RETRY_WAIT", "60")),
        help="Seconds to wait before retrying after a failed upload attempt.",
    )
    parser.add_argument(
        "--token",
        default=os.getenv("MODELSCOPE_API_TOKEN")
        or local_env.get("MODELSCOPE_API_TOKEN"),
        help=(
            "ModelScope access token. Prefer setting MODELSCOPE_API_TOKEN; "
            "local .modelscope_upload.env is also supported."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only scan and print what would be uploaded.",
    )
    parser.add_argument(
        "--ignore",
        action="append",
        default=[],
        help="Additional ignore glob. Can be passed multiple times.",
    )
    parser.add_argument(
        "--profile",
        choices=("full", "lite"),
        default=os.getenv("MODELSCOPE_UPLOAD_PROFILE", "full"),
        help=(
            "full uploads all non-cache project files. lite skips large reusable "
            "model/dataset caches and intermediate training checkpoints."
        ),
    )
    parser.add_argument(
        "--staging-folder",
        default=os.getenv(
            "MODELSCOPE_STAGING_FOLDER",
            str(PROJECT_ROOT / "upload" / "modelscope_staging"),
        ),
        help=(
            "Temporary hardlink mirror used to avoid SDK traversal of ignored "
            "or permission-denied folders."
        ),
    )
    parser.add_argument(
        "--as-archive",
        action="store_true",
        help="Create one zip archive from the selected files and upload that single file.",
    )
    parser.add_argument(
        "--archive-path",
        default=os.getenv(
            "MODELSCOPE_ARCHIVE_PATH",
            str(PROJECT_ROOT / "upload" / "rexgroundingct_project_lite.zip"),
        ),
        help="Local zip path used with --as-archive.",
    )
    parser.add_argument(
        "--archive-path-in-repo",
        default=os.getenv(
            "MODELSCOPE_ARCHIVE_PATH_IN_REPO",
            "rexgroundingct_project_lite.zip",
        ),
        help="Destination path for the zip archive inside the ModelScope repo.",
    )
    return parser.parse_args()


def matches_any(path: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(path, pattern) for pattern in patterns)


def should_prune_dir(rel_dir: str, ignore_patterns: list[str]) -> bool:
    if not rel_dir:
        return False
    rel_dir = rel_dir.replace("\\", "/").strip("/")
    return matches_any(rel_dir, ignore_patterns) or matches_any(
        f"{rel_dir}/", ignore_patterns
    ) or matches_any(f"{rel_dir}/placeholder", ignore_patterns)


def collect_files(folder: Path, ignore_patterns: list[str]) -> tuple[list[Path], int]:
    files: list[Path] = []
    total_bytes = 0
    progress = tqdm(desc="[Scanning]", unit="file")

    for current_root, dirs, filenames in os.walk(folder):
        current_path = Path(current_root)
        kept_dirs = []
        for dirname in dirs:
            dir_path = current_path / dirname
            rel_dir = dir_path.relative_to(folder).as_posix()
            if not should_prune_dir(rel_dir, ignore_patterns):
                kept_dirs.append(dirname)
        dirs[:] = kept_dirs

        for filename in filenames:
            path = current_path / filename
            rel = path.relative_to(folder).as_posix()
            if matches_any(rel, ignore_patterns):
                continue
            files.append(path)
            total_bytes += path.stat().st_size
            progress.update(1)

    progress.close()

    return files, total_bytes


def format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{num_bytes} B"


def ensure_safe_staging_path(staging: Path) -> None:
    upload_root = (PROJECT_ROOT / "upload").resolve()
    staging = staging.resolve()
    if staging == upload_root or upload_root not in staging.parents:
        raise ValueError(f"Refusing unsafe staging folder: {staging}")


def build_staging_folder(source_root: Path, files: list[Path], staging: Path) -> None:
    ensure_safe_staging_path(staging)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    for source in tqdm(files, desc="[Staging hardlinks]", unit="file"):
        rel = source.relative_to(source_root)
        target = staging / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)


def build_zip_archive(source_root: Path, files: list[Path], archive_path: Path) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if archive_path.exists():
        archive_path.unlink()

    with zipfile.ZipFile(
        archive_path,
        mode="w",
        compression=zipfile.ZIP_STORED,
        allowZip64=True,
    ) as zf:
        for source in tqdm(files, desc="[Building zip]", unit="file"):
            arcname = source.relative_to(source_root).as_posix()
            zf.write(source, arcname)


def upload_archive_with_retries(
    api: HubApi,
    args: argparse.Namespace,
    archive_path: Path,
) -> object:
    commit_info = None
    for attempt in range(1, args.retries + 2):
        try:
            print(f"Archive upload attempt {attempt}/{args.retries + 1}...", flush=True)
            commit_info = api.upload_file(
                path_or_fileobj=str(archive_path),
                path_in_repo=args.archive_path_in_repo,
                repo_id=args.repo_id,
                token=args.token,
                repo_type="dataset",
                commit_message=f"Upload {args.archive_path_in_repo}",
                commit_description="Single-file archive upload for reliable transfer.",
                disable_tqdm=False,
                revision=args.revision,
            )
            break
        except Exception as exc:
            if attempt > args.retries:
                raise
            print(f"Archive upload attempt failed: {exc}", flush=True)
            print(f"Retrying in {args.retry_wait} seconds...", flush=True)
            time.sleep(args.retry_wait)
    return commit_info


def upload_folder_with_retries(
    api: HubApi,
    args: argparse.Namespace,
    staging: Path,
    ignore_patterns: list[str],
) -> object:
    commit_info = None
    for attempt in range(1, args.retries + 2):
        try:
            print(f"Upload attempt {attempt}/{args.retries + 1}...", flush=True)
            commit_info = api.upload_folder(
                repo_id=args.repo_id,
                folder_path=str(staging),
                path_in_repo=args.path_in_repo,
                repo_type="dataset",
                commit_message="Upload full ReXGroundingCT project",
                commit_description=(
                    "Complete project backup including data, outputs, scripts, docs, "
                    "and models."
                ),
                token=args.token,
                max_workers=args.workers,
                revision=args.revision,
                ignore_patterns=ignore_patterns,
            )
            break
        except Exception as exc:
            if attempt > args.retries:
                raise
            print(f"Upload attempt failed: {exc}", flush=True)
            print(f"Retrying in {args.retry_wait} seconds...", flush=True)
            time.sleep(args.retry_wait)
    return commit_info


def main() -> None:
    args = parse_args()
    folder = Path(args.folder).resolve()
    ignore_patterns = DEFAULT_IGNORE_PATTERNS.copy()
    if args.profile == "lite":
        ignore_patterns += LITE_IGNORE_PATTERNS
    ignore_patterns += args.ignore

    if not folder.exists():
        raise FileNotFoundError(f"Folder does not exist: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a folder: {folder}")

    print(f"Repo: {args.repo_id}", flush=True)
    print(f"Folder: {folder}", flush=True)
    print(f"Staging: {Path(args.staging_folder).resolve()}", flush=True)
    print(f"Revision: {args.revision}", flush=True)
    print(f"Workers: {args.workers}", flush=True)
    print(f"Profile: {args.profile}", flush=True)
    print(f"As archive: {args.as_archive}", flush=True)
    print("Ignore patterns:", ", ".join(ignore_patterns), flush=True)

    files, total_bytes = collect_files(folder, ignore_patterns)
    print(
        f"Ready to upload {len(files)} files, total {format_size(total_bytes)}.",
        flush=True,
    )

    if args.dry_run:
        print("Dry run complete. No files were uploaded.", flush=True)
        return

    if not args.token:
        raise RuntimeError(
            "Missing ModelScope token. Set MODELSCOPE_API_TOKEN in PyCharm "
            "or pass --token on the command line."
        )

    api = HubApi()
    api.login(args.token)

    if args.as_archive:
        archive_path = Path(args.archive_path).resolve()
        print(f"Building archive: {archive_path}", flush=True)
        build_zip_archive(folder, files, archive_path)
        print(f"Archive size: {format_size(archive_path.stat().st_size)}", flush=True)
        commit_info = upload_archive_with_retries(api, args, archive_path)
    else:
        staging = Path(args.staging_folder).resolve()
        print("Building staging folder with hardlinks...", flush=True)
        build_staging_folder(folder, files, staging)
        commit_info = upload_folder_with_retries(api, args, staging, ignore_patterns)

    print("Upload finished.", flush=True)
    print(commit_info, flush=True)


if __name__ == "__main__":
    main()
