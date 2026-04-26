import json
import re
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request


DATASET_PATH = "clover259/ReXGroundingCT-2d"
BASE = "https://www.modelscope.cn"


def fetch(url: str):
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Accept": "application/json, text/html;q=0.9, */*;q=0.8",
        },
    )
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    with urllib.request.urlopen(req, context=ctx, timeout=20) as resp:
        body = resp.read()
        ctype = resp.headers.get("Content-Type", "")
        return resp.status, ctype, body


def try_url(url: str):
    print(f"\n=== {url} ===")
    try:
        status, ctype, body = fetch(url)
        print(f"status={status}")
        print(f"content_type={ctype}")
        text = body.decode("utf-8", errors="replace")
        print(text[:2000])
        return text
    except urllib.error.HTTPError as e:
        print(f"http_error={e.code}")
        try:
            print(e.read().decode('utf-8', errors='replace')[:1000])
        except Exception:
            pass
    except Exception as e:
        print(f"error={type(e).__name__}: {e}")
    return None


def extract_candidates(html: str):
    print("\n=== extracted_candidates ===")
    patterns = [
        r"README[^\"'<]{0,80}",
        r"repoFiles[^<]{0,200}",
        r"fileList[^<]{0,200}",
        r"datasetId[^<]{0,120}",
        r"revision[^<]{0,120}",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, html, flags=re.IGNORECASE)
        if matches:
            print(pattern)
            for item in matches[:10]:
                print(item)


def main():
    owner, name = DATASET_PATH.split("/", 1)
    urls = [
        f"{BASE}/datasets/{DATASET_PATH}",
        f"{BASE}/api/v1/datasets/{DATASET_PATH}",
        f"{BASE}/api/v1/datasets/{owner}/{name}/repo/tree",
        f"{BASE}/api/v1/datasets/{owner}/{name}/repo/tree?Revision=master&Root=",
        f"{BASE}/api/v1/datasets/{owner}/{name}/repo/file?FilePath=README.md&Revision=master",
        f"{BASE}/api/v1/datasets/{owner}/{name}/repo/file?FilePath=README_CN.md&Revision=master",
        f"{BASE}/datasets/{DATASET_PATH}/files",
    ]

    html = None
    for url in urls:
        text = try_url(url)
        if html is None and text and "html" in text.lower():
            html = text

    if html:
        extract_candidates(html)


if __name__ == "__main__":
    sys.exit(main())
