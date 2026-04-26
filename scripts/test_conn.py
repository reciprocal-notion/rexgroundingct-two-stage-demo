import os
import tempfile
from pathlib import Path

from modelscope.hub.api import HubApi

def test_upload():
    token = os.getenv("MODELSCOPE_API_TOKEN")
    repo_id = os.getenv("MODELSCOPE_REPO_ID", "clover259/demo")
    if not token:
        raise RuntimeError("Missing MODELSCOPE_API_TOKEN.")

    api = HubApi()
    api.login(token)

    temp_path = Path(tempfile.gettempdir()) / "modelscope_connection_test.txt"
    temp_path.write_text("test\n", encoding="utf-8")
    
    try:
        api.upload_file(
            path_or_fileobj=str(temp_path),
            path_in_repo="connection_test.txt",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Connection test",
        )
        print("Test upload successful!")
    except Exception as e:
        print(f"Test upload failed: {e}")

if __name__ == "__main__":
    test_upload()
