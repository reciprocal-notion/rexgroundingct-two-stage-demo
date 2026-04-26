import sys
import os

from modelscope.hub.api import HubApi

def check_and_create():
    token = os.getenv("MODELSCOPE_API_TOKEN")
    repo_id = os.getenv("MODELSCOPE_REPO_ID", "clover259/demo")
    if not token:
        raise RuntimeError("Missing MODELSCOPE_API_TOKEN.")

    api = HubApi()
    api.login(token)
    
    try:
        print(f"Checking if repo {repo_id} exists...")
        # 尝试获取仓库信息
        api.get_dataset_info(repo_id=repo_id)
        print("Repo exists.")
    except Exception as e:
        print(f"Repo check failed: {e}")
        print(f"Attempting to create repo {repo_id}...")
        try:
            api.create_repo(
                repo_id=repo_id,
                repo_type="dataset",
                visibility=1, # 1 为私有, 5 为公开。根据需要设置。
                license="Apache License 2.0"
            )
            print("Repo created successfully.")
        except Exception as create_e:
            print(f"Failed to create repo: {create_e}")
            # 也可以尝试列出当前用户的所有仓库，看看 namespace 是否正确
            try:
                user_info = api.get_user_info()
                print(f"Current user: {user_info.get('username')}")
            except:
                pass

if __name__ == "__main__":
    check_and_create()
