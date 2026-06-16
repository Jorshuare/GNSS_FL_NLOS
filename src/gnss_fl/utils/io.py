"""I/O helpers: dataset hashing for the manifest, checkpoint save/load (Phase B0+)."""

from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_of_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Stream a file through SHA-256. Used to verify datasets against data/manifest.yaml."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()
