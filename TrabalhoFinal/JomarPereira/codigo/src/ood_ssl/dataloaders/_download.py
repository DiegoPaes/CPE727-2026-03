"""Tiny resumable-free downloader with md5 check and mirror fallback."""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(urls: list[str], dest: Path, md5: str | None = None) -> Path:
    """Download the first working URL to `dest` (atomic via .part). No-op if dest exists and md5 matches."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (md5 is None or md5sum(dest) == md5):
        return dest
    errors = []
    for url in urls:
        part = dest.with_suffix(dest.suffix + ".part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ood_ssl-data/0.1"})
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if md5 is not None and md5sum(part) != md5:
                raise IOError(f"md5 mismatch for {url}")
            part.replace(dest)
            return dest
        except Exception as e:  # noqa: BLE001 - try next mirror
            errors.append(f"{url}: {e}")
            part.unlink(missing_ok=True)
    raise RuntimeError("all mirrors failed:\n" + "\n".join(errors))
