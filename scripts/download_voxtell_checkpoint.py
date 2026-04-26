import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="mrokuss/VoxTell")
    parser.add_argument("--model-name", default="voxtell_v1.1")
    parser.add_argument("--local-dir", type=Path, default=Path("data/voxtell_ckpt"))
    args = parser.parse_args()

    args.local_dir.mkdir(parents=True, exist_ok=True)
    download_path = snapshot_download(
        repo_id=args.repo_id,
        allow_patterns=[f"{args.model_name}/*", "*.json"],
        local_dir=str(args.local_dir),
    )
    model_dir = Path(download_path) / args.model_name
    print(model_dir.resolve())


if __name__ == "__main__":
    main()
