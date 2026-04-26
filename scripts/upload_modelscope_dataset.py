import os
from pathlib import Path

from modelscope.hub.api import HubApi


def main() -> None:
    token = os.environ["MODELSCOPE_API_TOKEN"]
    repo_id = os.environ["MODELSCOPE_REPO_ID"]
    folder_path = Path(os.environ["MODELSCOPE_FOLDER"]).resolve()

    api = HubApi()
    commit_info = api.upload_folder(
        repo_id=repo_id,
        folder_path=str(folder_path),
        repo_type="dataset",
        commit_message="Upload derived Stage 2 dataset and metadata",
        commit_description="Upload manifests, component-level masks, ROI patches, and dataset README.",
        token=token,
        max_workers=8,
        revision="master",
    )
    print(commit_info)


if __name__ == "__main__":
    main()
