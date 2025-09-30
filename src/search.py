# search.py
from __future__ import annotations
import numpy as np
import pandas as pd
import faiss
from pathlib import Path

from .config import INDEX_DIR
from .models import ClipEmbedder

FAISS_PATH = Path(INDEX_DIR) / "faiss.index"
META_PATH = Path(INDEX_DIR) / "meta.parquet"

def _load_index_and_meta() -> tuple[faiss.Index, pd.DataFrame]:
    """Load FAISS index and metadata (raises if missing)."""
    if not FAISS_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError("FAISS index or meta.parquet not found — run ingestion first.")
    index = faiss.read_index(str(FAISS_PATH))
    meta = pd.read_parquet(META_PATH)
    return index, meta


def _normalize_rows(arr: np.ndarray) -> np.ndarray:
    """L2 normalize row-wise for cosine search."""
    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
    return (arr / norms).astype("float32", copy=False)


def search_text(query: str, k: int = 5) -> pd.DataFrame:
    """
    Embed a text query and search top-k similar segments in FAISS.
    Returns a DataFrame of (video_path, t_start, t_end, score).
    """
    index, meta = _load_index_and_meta()
    emb = ClipEmbedder()

    # Compute query embedding
    q = emb.embed_text(query)
    if q.ndim == 1:
        q = q.reshape(1, -1)
    q = _normalize_rows(q)

    # Dimension sanity check
    if index.d != q.shape[1]:
        raise ValueError(
            f"FAISS index dim ({index.d}) does not match query dim ({q.shape[1]}). "
            f"Rebuild your index with the current model."
        )

    # Perform similarity search
    sims, ids = index.search(q, k)
    sims, ids = sims[0], ids[0]

    # Handle out-of-range IDs (can happen if index empty)
    valid_mask = (ids >= 0) & (ids < len(meta))
    ids = ids[valid_mask]
    sims = sims[valid_mask]

    results = meta.iloc[ids].copy()
    results["score"] = sims
    results = results.sort_values("score", ascending=False).reset_index(drop=True)
    return results[["video_path", "t_start", "t_end", "score"]]
