import os
import time
import zipfile
from pathlib import Path

from modelscope.hub.api import HubApi
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPLOAD_DIR = PROJECT_ROOT / "upload"
LOCAL_ENV = PROJECT_ROOT / ".modelscope_upload.env"

ARCHIVES = [
    {
        "name": "rexgroundingct_modelscope_models.zip",
        "paths": [PROJECT_ROOT / "data" / "modelscope_models"],
        "description": "ModelScope model cache used by this experiment, including Qwen embedding weights.",
    },
    {
        "name": "rexgroundingct_2d_repo.zip",
        "paths": [PROJECT_ROOT / "data" / "rexgroundingct_2d_repo"],
        "description": "Local ReXGroundingCT 2D data repository snapshot.",
    },
    {
        "name": "rexgroundingct_stage2_checkpoints.zip",
        "paths": sorted((PROJECT_ROOT / "outputs" / "stage2_stunet_full").glob("epoch_*.pt")),
        "description": "Stage 2 STU-Net epoch checkpoint files.",
    },
]


README_TEXT = """# ReXGroundingCT Two-Stage Prototype Backup

This dataset repository stores a backup of the local two-stage ReXGroundingCT prototype.

## Files

- `rexgroundingct_project_lite.zip`
  - Core project archive.
  - Includes scripts, docs, manifests, evaluation outputs, visualizations, and selected project data.
  - Excludes large reusable model/data caches and intermediate Stage 2 epoch checkpoints.

- `rexgroundingct_modelscope_models.zip`
  - ModelScope model cache used by the project.
  - Includes the Qwen embedding model files that were skipped by the lite project archive.

- `rexgroundingct_2d_repo.zip`
  - Local ReXGroundingCT 2D data repository snapshot.

- `rexgroundingct_stage2_checkpoints.zip`
  - Stage 2 STU-Net epoch checkpoint files from `outputs/stage2_stunet_full/epoch_*.pt`.

## Current Experiment

The validated experiment is the 50-CT subset run under `subset50_fixed` output names.

Key local outputs include:

- `outputs/stage1_voxtell_baseline_subset50_fixed/`
- `outputs/stage1_voxtell_proposals_subset50_fixed/proposal_manifest.jsonl`
- `outputs/stage2_on_stage1_proposals_subset50_fixed/stage2_result_manifest.jsonl`
- `outputs/stage2_on_stage1_proposals_clustered_subset50_fixed/`
- `outputs/two_stage_subset50_fixed_summary.json`
- `outputs/eval_two_stage_pipeline_subset50_fixed_full.json`
- `outputs/visualizations/visualization_index.csv`
- `outputs/visualizations/visualization_index.json`

## Notes

Stage 1 uses VoxTell as a prompt-conditioned coarse localizer. Stage 1 masks are converted into connected-component ROI boxes, and Stage 2 uses STU-Net to segment each ROI.

The current bottleneck is Stage 1 recall. Stage 2 improves results when the Stage 1 proposal covers the target, but cannot recover lesions outside the ROI.
"""


def read_local_env() -> dict[str, str]:
    if not LOCAL_ENV.exists():
        return {}
    values: dict[str, str] = {}
    for line in LOCAL_ENV.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{num_bytes} B"


def iter_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(p for p in path.rglob("*") if p.is_file())
        elif path.is_file():
            files.append(path)
    return sorted(files)


def build_zip(name: str, files: list[Path]) -> Path:
    archive_path = UPLOAD_DIR / name
    if archive_path.exists():
        archive_path.unlink()
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for file_path in tqdm(files, desc=f"[Building {name}]", unit="file"):
            arcname = file_path.relative_to(PROJECT_ROOT).as_posix()
            zf.write(file_path, arcname)
    print(f"Built {archive_path} ({format_size(archive_path.stat().st_size)})", flush=True)
    return archive_path


def upload_file_with_retries(
    api: HubApi,
    *,
    token: str,
    repo_id: str,
    local_path: Path,
    path_in_repo: str,
    message: str,
    description: str,
    retries: int = 8,
    retry_wait: int = 90,
) -> None:
    for attempt in range(1, retries + 2):
        try:
            print(f"Uploading {path_in_repo} attempt {attempt}/{retries + 1}...", flush=True)
            info = api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                token=token,
                repo_type="dataset",
                commit_message=message,
                commit_description=description,
                disable_tqdm=False,
                revision="master",
            )
            print(info, flush=True)
            return
        except Exception as exc:
            if attempt > retries:
                raise
            print(f"Upload failed: {exc}", flush=True)
            print(f"Retrying in {retry_wait} seconds...", flush=True)
            time.sleep(retry_wait)


def main() -> None:
    env = read_local_env()
    token = os.getenv("MODELSCOPE_API_TOKEN") or env.get("MODELSCOPE_API_TOKEN")
    repo_id = os.getenv("MODELSCOPE_REPO_ID") or env.get("MODELSCOPE_REPO_ID") or "clover259/demo"
    if not token:
        raise RuntimeError("Missing MODELSCOPE_API_TOKEN.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    api = HubApi()
    api.login(token)

    readme_path = UPLOAD_DIR / "modelscope_README.md"
    readme_path.write_text(README_TEXT, encoding="utf-8")

    for spec in ARCHIVES:
        files = iter_files(spec["paths"])
        total_bytes = sum(path.stat().st_size for path in files)
        print(
            f"{spec['name']}: {len(files)} files, {format_size(total_bytes)}",
            flush=True,
        )
        archive_path = build_zip(spec["name"], files)
        upload_file_with_retries(
            api,
            token=token,
            repo_id=repo_id,
            local_path=archive_path,
            path_in_repo=spec["name"],
            message=f"Upload {spec['name']}",
            description=spec["description"],
        )

    upload_file_with_retries(
        api,
        token=token,
        repo_id=repo_id,
        local_path=readme_path,
        path_in_repo="README.md",
        message="Add dataset README",
        description="Describe uploaded project archives and experiment state.",
    )
    print("Remaining archive upload complete.", flush=True)


if __name__ == "__main__":
    main()
