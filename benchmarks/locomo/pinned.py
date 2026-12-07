"""Download a file only when its URL is pinned to a commit and the bytes match.

A file already on disk is a cache hit only when both the byte size and the SHA-256
match. A truncated or flipped file is downloaded again. The download lands in a
sibling ``*.partial`` file and replaces the destination only after the check passes.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

_COMMIT = re.compile(r"[0-9a-f]{40}")
_BRANCHES = {"main", "master", "head", "develop", "dev"}
_RECEIPT_KEYS = ("id", "url", "sha256", "bytes", "filename")


def url_is_pinned(url: str) -> bool:
    """True when a path segment is a 40-hex commit and no segment is a branch name."""
    parts = [part for part in urllib.parse.urlparse(url).path.split("/") if part]
    if any(part.lower() in _BRANCHES for part in parts):
        return False
    return any(_COMMIT.fullmatch(part) for part in parts)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _matches(path: Path, sha256: str, nbytes: int) -> bool:
    path = Path(path)
    if not path.is_file():
        return False
    if path.stat().st_size != nbytes:
        return False
    return file_sha256(path) == sha256


def verify_file(path: Path, sha256: str, nbytes: int) -> None:
    """Print the hash, or exit non-zero when the size or checksum does not match."""
    sha256 = sha256.lower()
    if not _matches(path, sha256, int(nbytes)):
        print(f"checksum or size mismatch: {path}", file=sys.stderr)
        raise SystemExit(1)
    print(f"{sha256}  {path}")


def fetch_pinned(url: str, dest: Path, sha256: str, nbytes: int, *, read_url=None) -> dict:
    """Fetch ``url`` into ``dest``. Re-download when the existing file fails the pin."""
    if not url_is_pinned(url):
        print(f"refusing unpinned URL (need a commit SHA, not a branch): {url}", file=sys.stderr)
        raise SystemExit(1)
    dest = Path(dest)
    sha256 = sha256.lower()
    nbytes = int(nbytes)
    if _matches(dest, sha256, nbytes):
        print(f"{sha256}  {dest}")
        return {"url": url, "sha256": sha256, "bytes": nbytes, "filename": dest.name, "cached": True}
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".partial")
    try:
        if read_url is None:
            urllib.request.urlretrieve(url, partial)
        else:
            partial.write_bytes(read_url(url))
        if not _matches(partial, sha256, nbytes):
            print(f"checksum or size mismatch for {dest.name}", file=sys.stderr)
            raise SystemExit(1)
        partial.replace(dest)
    finally:
        if partial.exists():
            partial.unlink()
    print(f"{sha256}  {dest}")
    return {"url": url, "sha256": sha256, "bytes": nbytes, "filename": dest.name, "cached": False}


def load_inputs(path: Path | None = None) -> dict:
    path = Path(path) if path else Path(__file__).with_name("inputs.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    for item in data.get("files") or []:
        if not url_is_pinned(str(item.get("url") or "")):
            raise SystemExit(f"manifest URL is not pinned to a commit: {item.get('id')}")
    return data


def receipt_document(entries: list[dict]) -> dict:
    """Hashes and sizes only. Never the downloaded bytes."""
    files = []
    for entry in entries:
        files.append({key: entry[key] for key in _RECEIPT_KEYS if key in entry})
    return {"files": files}
