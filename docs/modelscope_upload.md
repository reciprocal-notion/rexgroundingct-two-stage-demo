# ModelScope Upload

Use `scripts/upload_full_to_modelscope.py` for the full project upload.

## PyCharm Configuration

Set the script path to:

```text
scripts/upload_full_to_modelscope.py
```

The repo already has a local `.modelscope_upload.env` file for this machine.
You can also set environment variables in PyCharm to override it:

```text
MODELSCOPE_API_TOKEN=your_modelscope_token
MODELSCOPE_REPO_ID=clover259/demo
```

Optional parameters:

```text
--dry-run
--workers 8
--retries 5
--retry-wait 60
--profile lite
--as-archive
--path-in-repo backup-folder
--ignore "tmp/**"
```

Run this first to verify file scanning without uploading:

```powershell
C:\Users\Sunyucheng\anaconda3\envs\pytorch\python.exe scripts\upload_full_to_modelscope.py --dry-run
```

Then run without `--dry-run` to upload.

For this project, prefer:

```powershell
C:\Users\Sunyucheng\anaconda3\envs\pytorch\python.exe scripts\upload_full_to_modelscope.py --profile lite --as-archive --workers 8 --retries 8 --retry-wait 90
```

Archive mode uploads one zip file instead of asking the ModelScope SDK to process
more than ten thousand individual files.

## Progress Bars

The script shows a local scanning progress bar. The installed ModelScope SDK also supports tqdm progress bars during file upload and commit batching through `HubApi.upload_folder`.

## Default Ignored Paths

The script ignores transient/cache files by default:

```text
.modelscope_upload.env
.git/**
__pycache__/**
*/__pycache__/**
*.pyc
tmp/**
upload/**
data/modelscope_models/**             # with --profile lite
data/rexgroundingct_2d_repo/**         # with --profile lite
outputs/stage2_stunet_full/epoch_*.pt  # with --profile lite
```

During real uploads, the script creates `upload/modelscope_staging/` as a hardlink
mirror of the files that passed the ignore rules. This avoids ModelScope SDK
permission errors from ignored folders such as `tmp/**` without duplicating the
22GB project data.
