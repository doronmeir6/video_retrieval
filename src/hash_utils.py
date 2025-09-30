from __future__ import annotations
from pathlib import Path
import hashlib
import os

def sha256_file(path: str | os.PathLike, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def fast_fingerprint(path: str | os.PathLike) -> str:
    p = Path(path)
    s = p.stat()
    size_mtime = f"{s.st_size}:{int(s.st_mtime)}"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read(4 * 1024 * 1024))  # first 4MB
    return hashlib.sha256((size_mtime + ":" + h.hexdigest()).encode()).hexdigest()
