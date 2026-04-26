from modelscope.hub.api import HubApi
import os

def debug_user():
    token = os.getenv("MODELSCOPE_API_TOKEN")
    if not token:
        raise RuntimeError("Missing MODELSCOPE_API_TOKEN.")

    api = HubApi()
    api.login(token)
    
    try:
        user_info = api.get_user_info()
        print(f"Username: {user_info.get('username')}")
        print(f"User ID: {user_info.get('userid')}")
        
        # 尝试列出用户的数据集
        # 注意：不同版本的 SDK 方法名可能不同，我们尝试常用方法
        print("\nChecking datasets...")
        # 实际上 ModelScope SDK 并没有一个直接的 api.list_my_datasets()
        # 我们尝试创建一个测试仓库来观察默认 namespace
        test_repo = f"{user_info.get('username')}/test_connection_delete_me"
        print(f"Checking if we can access namespace: {user_info.get('username')}")
        
    except Exception as e:
        print(f"Error fetching user info: {e}")

if __name__ == "__main__":
    debug_user()
