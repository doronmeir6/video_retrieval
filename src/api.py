from __future__ import annotations
from pathlib import Path
import pandas as pd
from .ingest import ingest_folder
from .search import search_text
from .config import VIDEO_DIR


def ingest_new(
    folder: str | None = None,
    *,
    window_sec: float | None = None,
    stride_sec: float | None = None,
    frames_per_window: int | None = None,
    full_hash: bool = True,
    rebuild_on_changed_files: bool = False,
) -> dict:
    """Index only NEW videos; optionally rebuild if any changed files are detected."""
    kwargs = {}
    if window_sec is not None: kwargs["window_sec"] = float(window_sec)
    if stride_sec is not None: kwargs["stride_sec"] = float(stride_sec)
    if frames_per_window is not None: kwargs["frames_per_window"] = int(frames_per_window)

    return ingest_folder(
        folder=Path(folder) if folder else VIDEO_DIR,
        full_hash=full_hash,
        rebuild_on_changed_files=rebuild_on_changed_files,
        **kwargs,
    )

def search(query: str, k: int = 5) -> pd.DataFrame:
    """Return DataFrame: video_path, t_start, t_end, score (top-k)."""
    return search_text(query, k)
