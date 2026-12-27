import base64
from typing import Any
import httpx
from langchain_core.documents import Document
from app.config import settings

SUPPORTED_EXTS = (".md", ".py", ".ts", ".tsx", ".js", ".json", ".toml", ".yaml", ".yml", ".rst")


def fetch_repo_documents(
    owner: str,
    repo: str,
    ref: str = "main",
    max_files: int = 40,
    max_bytes: int = 25_000,
) -> list[Document]:
    headers = {"Accept": "application/vnd.github+json"}
    if settings.github_token:
        headers["Authorization"] = f"Bearer {settings.github_token}"

    tree_url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/{ref}?recursive=1"
    with httpx.Client(timeout=20.0, headers=headers) as client:
        tree_resp = client.get(tree_url)
        tree_resp.raise_for_status()
        tree: list[dict[str, Any]] = tree_resp.json().get("tree", [])

        docs: list[Document] = []
        for item in tree:
            if item.get("type") != "blob":
                continue
            path: str = item.get("path", "")
            size: int = int(item.get("size", 0))
            if not path.endswith(SUPPORTED_EXTS) or size > max_bytes:
                continue

            blob_url = f"https://api.github.com/repos/{owner}/{repo}/git/blobs/{item['sha']}"
            blob_resp = client.get(blob_url)
            blob_resp.raise_for_status()
            blob_data = blob_resp.json()
            raw_bytes = base64.b64decode(blob_data.get("content", ""))
            text = raw_bytes.decode("utf-8", errors="ignore").strip()
            if not text:
                continue

            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": f"github://{owner}/{repo}/{path}",
                        "repo": f"{owner}/{repo}",
                        "ref": ref,
                        "path": path,
                        "sha": item["sha"],
                    },
                )
            )
            if len(docs) >= max_files:
                break

        return docs
