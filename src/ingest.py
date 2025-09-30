# ingest.py
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import faiss

# --- project imports ---
from .config import INDEX_DIR as _INDEX_DIR_CONFIG
from .models import ClipEmbedder
from .utils_video import video_duration_sec, sample_frames
from . import hash_utils as hu  # flexible access to hashing functions


# =========================================================
# Paths / constants
# =========================================================

INDEX_DIR = Path(_INDEX_DIR_CONFIG).resolve()
INDEX_DIR.mkdir(parents=True, exist_ok=True)

FAISS_PATH = INDEX_DIR / "faiss.index"
META_PATH = INDEX_DIR / "meta.parquet"
MANIFEST_PATH = INDEX_DIR / "manifest.parquet"

# Toggle fast fingerprint vs full SHA256 (internal, no API param)
USE_FAST_FINGERPRINT = True

# Atomic write suffix
TMP_SUFFIX = ".tmp"


# =========================================================
# Data structures
# =========================================================

@dataclass
class VideoRow:
    file_path: str
    file_hash: str
    duration_sec: float


@dataclass
class SegmentRow:
    video_path: str
    t_start: float
    t_end: float


# =========================================================
# Helpers: hashing, IO, paths
# =========================================================

def _norm_path(p: str | Path) -> str:
    """Normalize to absolute posix path to avoid duplicates due to path style."""
    return str(Path(p).resolve().as_posix())


def _atomic_write_bytes(target: Path, data: bytes):
    """Write bytes atomically to avoid partial/corrupt artifacts."""
    tmp = target.with_suffix(target.suffix + TMP_SUFFIX)
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, target)


def _atomic_write_parquet(df: pd.DataFrame, target: Path):
    """Write parquet atomically."""
    tmp = target.with_suffix(target.suffix + TMP_SUFFIX)
    df.to_parquet(tmp, index=False)
    os.replace(tmp, target)


def _save_manifest(df: pd.DataFrame):
    _atomic_write_parquet(df, MANIFEST_PATH)


def _save_meta(df: pd.DataFrame):
    _atomic_write_parquet(df, META_PATH)


def _save_faiss(index: faiss.Index):
    index_bytes = faiss.serialize_index(index)
    _atomic_write_bytes(FAISS_PATH, index_bytes)


def _index_health() -> bool:
    """
    Basic health check:
    - META exists, non-empty, and has required columns
    - FAISS exists and non-empty
    Used to auto-recover from interrupted first runs.
    """
    try:
        if not META_PATH.exists() or META_PATH.stat().st_size == 0:
            return False
        if not FAISS_PATH.exists() or FAISS_PATH.stat().st_size == 0:
            return False
        meta = pd.read_parquet(META_PATH)
        if meta.empty:
            return False
        need = {"video_path", "t_start", "t_end"}
        return need.issubset(meta.columns)
    except Exception:
        return False


def _load_manifest_tolerant() -> pd.DataFrame:
    """
    Load manifest and normalize to the canonical schema:
      file_path, file_hash, duration_sec
    Tolerates older names like: path/filepath/video_path, sha256/fast_hash/hash, duration/dur_sec.
    Returns an empty, normalized frame if missing/corrupt.
    """
    required = ["file_path", "file_hash", "duration_sec"]
    if not MANIFEST_PATH.exists() or MANIFEST_PATH.stat().st_size == 0:
        return pd.DataFrame(columns=required)

    try:
        mf = pd.read_parquet(MANIFEST_PATH)
    except Exception:
        return pd.DataFrame(columns=required)

    renames = {
        "path": "file_path",
        "filepath": "file_path",
        "video_path": "file_path",
        "hash": "file_hash",
        "sha256": "file_hash",
        "fast_hash": "file_hash",
        "duration": "duration_sec",
        "dur_sec": "duration_sec",
    }
    mf = mf.rename(columns=renames)

    for col in required:
        if col not in mf.columns:
            mf[col] = np.nan if col != "file_path" else ""

    mf = mf[required].copy()
    mf["file_path"] = mf["file_path"].fillna("").map(lambda p: _norm_path(p) if p else "")
    mf = mf[mf["file_path"] != ""].copy()
    return mf


def _hash_for_file(p: Path) -> str:
    """
    Pick the fastest available reliable fingerprint in hash_utils:
    - prefer fast_fingerprint if USE_FAST_FINGERPRINT and available
    - else prefer sha256_file / file_sha256 if available
    """
    if USE_FAST_FINGERPRINT and hasattr(hu, "fast_fingerprint"):
        return hu.fast_fingerprint(p)
    if hasattr(hu, "sha256_file"):
        return hu.sha256_file(p)
    if hasattr(hu, "file_sha256"):
        return hu.file_sha256(p)
    # Fallback: minimal SHA256
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# =========================================================
# Video enumeration and segmentation
# =========================================================

def _enumerate_videos(folder: Path) -> pd.DataFrame:
    """
    Scan a folder for supported video files and compute (path, hash, duration).
    """
    rows: List[VideoRow] = []
    for p in sorted(folder.glob("**/*")):
        if not p.is_file():
            continue
        if p.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}:
            continue
        norm = _norm_path(p)
        try:
            h = _hash_for_file(p)
            dur = float(video_duration_sec(p))
        except Exception:
            # Skip unreadable files quietly
            continue
        rows.append(VideoRow(norm, h, dur))

    if not rows:
        return pd.DataFrame(columns=["file_path", "file_hash", "duration_sec"])

    return pd.DataFrame(rows)


def _segment_windows(dur: float, window_sec: float, stride_sec: float) -> List[Tuple[float, float]]:
    """
    Produce non-empty windows [t_start, t_end] across a duration.
    """
    if window_sec <= 0 or stride_sec <= 0 or dur <= 0:
        return []
    out: List[Tuple[float, float]] = []
    t = 0.0
    while t < dur:
        ts = t
        te = min(dur, t + window_sec)
        if te > ts + 1e-6:
            out.append((float(ts), float(te)))
        t += stride_sec
    return out


# =========================================================
# Embedding
# =========================================================

def _embed_segment(
    emb,
    video_path: str,
    t_start: float,
    t_end: float,
    frames_per_window: int,
) -> np.ndarray | None:
    frames = sample_frames(video_path, t_start, t_end, frames_per_window)
    if not frames:
        return None

    # Get embeddings
    vecs = emb.embed_images(frames)  # may be np.ndarray or torch.Tensor or list

    # ---- Coerce to numpy 2D (K, D) ----
    try:
        import torch
        if isinstance(vecs, torch.Tensor):
            vecs = vecs.detach().cpu().numpy()
    except Exception:
        pass

    if isinstance(vecs, list):
        vecs = np.stack([np.asarray(v) for v in vecs], axis=0)

    vecs = np.asarray(vecs)
    if vecs.ndim == 1:
        # Single vector returned: make it (1, D)
        vecs = vecs.reshape(1, -1)
    elif vecs.ndim > 2:
        # Unexpected extra dims: flatten last dim
        vecs = vecs.reshape(vecs.shape[0], -1)

    if vecs.size == 0:
        return None

    # Average across frames -> (D,)
    vec = vecs.mean(axis=0).astype("float32", copy=False)
    return vec


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    """
    Safely L2-normalize rows (handles 1D or 2D input).
    - If input is 1D (D,), returns (1, D).
    - If input is 2D (N, D), returns (N, D).
    """
    if arr.ndim == 1:
        norm = np.linalg.norm(arr) + 1e-12
        return (arr / norm).reshape(1, -1).astype("float32", copy=False)
    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
    return (arr / norms).astype("float32", copy=False)


def _probe_dim_from_embedder(emb: ClipEmbedder) -> int:
    """
    Determine image embedding dimension without relying on emb.vision_dim.
    """
    dummy = np.zeros((224, 224, 3), dtype=np.uint8)
    try:
        return int(emb.embed_images([dummy]).shape[1])
    except AttributeError:
        return int(emb.embed_image(dummy).shape[0])


# =========================================================
# Index building
# =========================================================

def _index_new_rows(
    new_rows: pd.DataFrame,
    emb: ClipEmbedder,
    window_sec: float,
    stride_sec: float,
    frames_per_window: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    For each new video, create segment metadata + embeddings.
    Returns (meta_df, vectors_array). If nothing embedded, returns empty meta and (0, D) array.
    """
    meta_recs: List[SegmentRow] = []
    vecs: List[np.ndarray] = []

    for _, r in new_rows.iterrows():
        vpath = r["file_path"]
        dur = float(r["duration_sec"])
        windows = _segment_windows(dur, window_sec, stride_sec)
        for ts, te in windows:
            vec = _embed_segment(emb, vpath, ts, te, frames_per_window)
            if vec is None:
                continue
            meta_recs.append(SegmentRow(vpath, ts, te))
            vecs.append(vec)

    if not meta_recs:
        d = _probe_dim_from_embedder(emb)
        return pd.DataFrame(columns=["video_path", "t_start", "t_end"]), np.zeros((0, d), dtype="float32")

    meta_df = pd.DataFrame([s.__dict__ for s in meta_recs])
    arr = np.stack(vecs, axis=0).astype("float32", copy=False)
    print(f"[ingest] vecs shape (after stack) = {arr.shape}")  # expect (N, D)
    return meta_df, arr


def _build_ip_index(vecs: np.ndarray) -> faiss.Index:
    """Build a cosine-as-dot-product index (vectors are already L2-normalized)."""
    d = int(vecs.shape[1])
    index = faiss.IndexFlatIP(d)
    index.add(vecs.astype("float32", copy=False))
    return index


# =========================================================
# Rebuild path
# =========================================================

def _rebuild_all(
    videos_df: pd.DataFrame,
    window_sec: float,
    stride_sec: float,
    frames_per_window: int,
) -> Dict[str, int | bool]:
    """
    Full rebuild from the current set of videos:
    - Remove existing artifacts
    - Index all videos from scratch
    """
    for p in [FAISS_PATH, META_PATH, MANIFEST_PATH]:
        if p.exists():
            p.unlink()

    if videos_df.empty:
        return {"indexed_segments": 0, "indexed_videos": 0, "skipped_videos": 0, "rebuild": True}

    emb = ClipEmbedder()
    meta_df, vecs = _index_new_rows(videos_df, emb, window_sec, stride_sec, frames_per_window)

    if meta_df.empty or vecs.shape[0] == 0:
        # Write consistent empty state (dimension is still probed)
        _save_meta(pd.DataFrame(columns=["video_path", "t_start", "t_end"]))
        d = _probe_dim_from_embedder(emb)
        index = _build_ip_index(vecs)
        print(f"[ingest] building FAISS with d={index.d}")  # expect 512

        _save_faiss(faiss.IndexFlatIP(d))
        _save_manifest(videos_df[["file_path", "file_hash", "duration_sec"]])
        return {"indexed_segments": 0, "indexed_videos": int(len(videos_df)), "skipped_videos": 0, "rebuild": True}

    index = _build_ip_index(vecs)
    print(f"[ingest] building FAISS with d={index.d}")  # expect 512

    _save_faiss(index)
    _save_meta(meta_df)
    _save_manifest(videos_df[["file_path", "file_hash", "duration_sec"]])

    return {
        "indexed_segments": int(vecs.shape[0]),
        "indexed_videos": int(len(videos_df)),
        "skipped_videos": 0,
        "rebuild": True,
    }


# =========================================================
# Public API
# =========================================================

def ingest_folder(
    folder: str | Path,
    window_sec: float = 8.0,
    stride_sec: float = 8.0,
    frames_per_window: int = 4,
    rebuild_on_changed_files: bool = True,
) -> Dict[str, int | bool]:
    """
    Incrementally ingest a folder of videos.
    - New files -> index and append to FAISS + META
    - Changed files -> full rebuild (safest default)
    - If manifest exists but index is missing/empty -> full rebuild (interrupted run recovery)
    - Dimension guard: if existing FAISS dim != current model dim -> full rebuild
    """
    folder = Path(folder).resolve()
    videos = _enumerate_videos(folder)
    if videos.empty:
        return {"indexed_segments": 0, "indexed_videos": 0, "skipped_videos": 0, "rebuild": False}

    # Normalize paths
    videos["file_path"] = videos["file_path"].map(_norm_path)

    # Load previous manifest (tolerant to old schema)
    manifest = _load_manifest_tolerant()

    # Health gate: if we have a manifest but index is not healthy -> force rebuild
    if len(manifest) > 0 and not _index_health():
        return _rebuild_all(videos, window_sec, stride_sec, frames_per_window)

    # Create embedder
    emb = ClipEmbedder()

    # Dimension guard: ensure FAISS index (if exists) matches current model
    if FAISS_PATH.exists():
        idx = faiss.read_index(str(FAISS_PATH))
        d_model = int(emb.embed_text("dummy").shape[-1])  # CLIP text dim == image dim
        if idx.d != d_model:
            print(f"[WARN] FAISS index dim ({idx.d}) != model dim ({d_model}) → rebuilding index")
            return _rebuild_all(videos, window_sec, stride_sec, frames_per_window)

    # Merge to find new/changed
    if {"file_path", "file_hash"}.issubset(manifest.columns):
        left = manifest[["file_path", "file_hash"]].rename(columns={"file_hash": "file_hash_old"})
    else:
        left = pd.DataFrame(columns=["file_path", "file_hash_old"])

    merged = videos.merge(left, on="file_path", how="left")
    is_new = merged["file_hash_old"].isna()
    is_changed = (~is_new) & (merged["file_hash"] != merged["file_hash_old"])

    if bool(is_changed.any()) and rebuild_on_changed_files:
        return _rebuild_all(videos, window_sec, stride_sec, frames_per_window)

    new_rows = merged[is_new].copy()
    skipped = len(videos) - len(new_rows)

    # If everything would be skipped but artifacts are not healthy -> rebuild
    if new_rows.empty and not _index_health():
        return _rebuild_all(videos, window_sec, stride_sec, frames_per_window)

    # Nothing to index
    if new_rows.empty:
        return {"indexed_segments": 0, "indexed_videos": 0, "skipped_videos": int(skipped), "rebuild": False}

    # Index new rows and append to existing index/meta (or create fresh)
    if FAISS_PATH.exists() and META_PATH.exists():
        # Append mode
        index = faiss.read_index(str(FAISS_PATH))
        meta_prev = pd.read_parquet(META_PATH)

        meta_new, vecs_new = _index_new_rows(new_rows, emb, window_sec, stride_sec, frames_per_window)
        if not meta_new.empty and vecs_new.shape[0] > 0:
            print(f"[ingest] appended {vecs_new.shape[0]} vecs; index.d={index.d}")
            index.add(vecs_new.astype("float32", copy=False))
            _save_faiss(index)
            _save_meta(pd.concat([meta_prev, meta_new], ignore_index=True))

            # Update manifest (dedupe by file_path, keep last)
            new_manifest = pd.concat(
                [manifest, videos[["file_path", "file_hash", "duration_sec"]]],
                ignore_index=True
            )
            new_manifest = new_manifest.sort_values("file_path").drop_duplicates("file_path", keep="last")
            _save_manifest(new_manifest)

            return {
                "indexed_segments": int(vecs_new.shape[0]),
                "indexed_videos": int(len(new_rows)),
                "skipped_videos": int(skipped),
                "rebuild": False,
            }
        else:
            # No vectors produced; still refresh manifest
            new_manifest = pd.concat(
                [manifest, videos[["file_path", "file_hash", "duration_sec"]]],
                ignore_index=True
            )
            new_manifest = new_manifest.sort_values("file_path").drop_duplicates("file_path", keep="last")
            _save_manifest(new_manifest)

            return {
                "indexed_segments": 0,
                "indexed_videos": 0,
                "skipped_videos": int(skipped),
                "rebuild": False,
            }
    else:
        # Fresh build from the new rows
        meta_df, vecs = _index_new_rows(new_rows, emb, window_sec, stride_sec, frames_per_window)
        if meta_df.empty or vecs.shape[0] == 0:
            _save_meta(pd.DataFrame(columns=["video_path", "t_start", "t_end"]))
            d = _probe_dim_from_embedder(emb)
            _save_faiss(faiss.IndexFlatIP(d))
            _save_manifest(videos[["file_path", "file_hash", "duration_sec"]])

            return {
                "indexed_segments": 0,
                "indexed_videos": int(len(new_rows)),
                "skipped_videos": int(skipped),
                "rebuild": False,
            }

        index = _build_ip_index(vecs)
        _save_faiss(index)
        _save_meta(meta_df)
        _save_manifest(videos[["file_path", "file_hash", "duration_sec"]])

        return {
            "indexed_segments": int(vecs.shape[0]),
            "indexed_videos": int(len(new_rows)),
            "skipped_videos": int(skipped),
            "rebuild": False,
        }


def ingest_new(
    folder: str | Path,
    window_sec: float = 8.0,
    stride_sec: float = 8.0,
    frames_per_window: int = 4,
    rebuild_on_changed_files: bool = True,
) -> Dict[str, int | bool]:
    """Convenience wrapper for API usage."""
    return ingest_folder(folder, window_sec, stride_sec, frames_per_window, rebuild_on_changed_files)
