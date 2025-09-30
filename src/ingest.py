from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
import json, faiss
from tqdm import tqdm

from .config import (
    VIDEO_DIR, INDEX_DIR, WINDOW_SEC, STRIDE_SEC, FRAMES_PER_WINDOW,
    OPENCLIP_MODEL, OPENCLIP_PRETRAINED
)
from .utils_video import video_duration_sec, sample_frames
from .models import ClipEmbedder
from .hash_utils import sha256_file  # swap to fast_fingerprint if you prefer speed

SUPPORTED_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}

MANIFEST = INDEX_DIR / "manifest.parquet"  # one row per video (path, hash, duration, segments, model)
META = INDEX_DIR / "meta.parquet"          # one row per segment (path, t_start, t_end)
FAISS_PATH = INDEX_DIR / "faiss.index"
MODEL_JSON = INDEX_DIR / "model.json"

def _load_manifest() -> pd.DataFrame:
    return pd.read_parquet(MANIFEST) if MANIFEST.exists() else pd.DataFrame(
        columns=["video_path","file_hash","duration_sec","n_segments","model","pretrained"]
    )

def _save_manifest(df: pd.DataFrame) -> None:
    df.drop_duplicates(subset=["video_path"], keep="last").to_parquet(MANIFEST, index=False)

def _save_model_info(model: str, pretrained: str) -> None:
    MODEL_JSON.write_text(json.dumps({"model": model, "pretrained": pretrained}))

def _ensure_same_model_or_raise(model_name: str, pretrained: str):
    if not MODEL_JSON.exists():
        return
    info = json.loads(MODEL_JSON.read_text())
    if info.get("model") != model_name or info.get("pretrained") != pretrained:
        raise RuntimeError(
            f"Index model mismatch: existing={info}, requested=({model_name}, {pretrained}). Rebuild required."
        )

def _gather_videos(folder: Path) -> list[Path]:
    return sorted([p for p in Path(folder).glob("**/*") if p.suffix.lower() in SUPPORTED_EXTS])

def _load_faiss():
    return faiss.read_index(str(FAISS_PATH)) if FAISS_PATH.exists() else None

def _write_faiss(index) -> None:
    faiss.write_index(index, str(FAISS_PATH))

def _create_flatip_index(dim: int):
    return faiss.IndexFlatIP(dim)  # cosine via normalized vectors

def _append_to_index(existing_index, new_vectors: np.ndarray):
    dim = new_vectors.shape[1]
    if existing_index is None:
        index = _create_flatip_index(dim)
        index.add(new_vectors.astype("float32"))
        return index
    if existing_index.d != dim:
        raise RuntimeError(f"Vector dimension mismatch: index.d={existing_index.d}, new={dim}")
    existing_index.add(new_vectors.astype("float32"))
    return existing_index

def _build_segments(video_path: Path, window_sec: float, stride_sec: float):
    dur = video_duration_sec(str(video_path))
    if dur <= 1e-6:
        return [(0.0, 0.0)], 0.0
    segs, t = [], 0.0
    while t < dur:
        t_end = min(t + window_sec, dur)
        segs.append((t, t_end))
        if stride_sec <= 0: break
        t += stride_sec
    if not segs:
        segs = [(0.0, min(window_sec, dur))]
    return segs, dur

def ingest_folder(
    folder: Path = VIDEO_DIR,
    out_meta: Path = META,
    window_sec: float = WINDOW_SEC,
    stride_sec: float = STRIDE_SEC,
    frames_per_window: int = FRAMES_PER_WINDOW,
    full_hash: bool = True,
    rebuild_on_changed_files: bool = False,
) -> dict:
    """Incremental ingest: index only NEW videos; optionally rebuild if any already-indexed file changed."""
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    _ensure_same_model_or_raise(OPENCLIP_MODEL, OPENCLIP_PRETRAINED)

    emb = ClipEmbedder(OPENCLIP_MODEL, OPENCLIP_PRETRAINED)
    manifest = _load_manifest()

    videos = _gather_videos(folder)
    if not videos:
        return {"indexed_segments": 0, "indexed_videos": 0, "skipped_videos": 0, "rebuild": False}

    # current hashes
    def compute_hash(p: Path) -> str:
        return sha256_file(p)  # switch to fast_fingerprint(p) if you prefer speed over cryptographic hash

    cur = pd.DataFrame(
        [{"video_path": str(v.resolve()), "file_hash": compute_hash(v)} for v in videos]
    )

    merged = cur.merge(manifest[["video_path","file_hash"]], on="video_path", how="left", suffixes=("", "_old"))
    is_new = merged["file_hash_old"].isna()
    is_changed = (~is_new) & (merged["file_hash"] != merged["file_hash_old"])

    if bool(is_changed.any()) and rebuild_on_changed_files:
        # full rebuild of current set
        return _rebuild_all(videos, emb, window_sec, stride_sec, frames_per_window, cur)

    new_rows = merged[is_new]
    skipped = len(videos) - len(new_rows)
    if new_rows.empty:
        return {"indexed_segments": 0, "indexed_videos": 0, "skipped_videos": int(skipped), "rebuild": False}

    records, vectors = [], []
    total_segments = 0

    for _, row in tqdm(new_rows.iterrows(), total=len(new_rows), desc="Indexing NEW videos"):
        vp = Path(row["video_path"])
        segs, dur = _build_segments(vp, window_sec, stride_sec)
        n_segs = 0
        for (ts, te) in segs:
            frames = sample_frames(str(vp), ts, te, frames_per_window)
            if not frames:
                continue
            vec = emb.embed_images(frames).astype("float32")
            vectors.append(vec)
            records.append({"video_path": str(vp), "t_start": float(ts), "t_end": float(te)})
            n_segs += 1
        total_segments += n_segs

        # update manifest row
        manifest = pd.concat([manifest, pd.DataFrame([{
            "video_path": str(vp),
            "file_hash": row["file_hash"],
            "duration_sec": dur,
            "n_segments": n_segs,
            "model": OPENCLIP_MODEL,
            "pretrained": OPENCLIP_PRETRAINED
        }])], ignore_index=True)

    if total_segments == 0:
        _save_manifest(manifest)
        return {"indexed_segments": 0, "indexed_videos": len(new_rows), "skipped_videos": int(skipped), "rebuild": False}

    vectors = np.vstack(vectors).astype("float32")

    # append meta
    new_meta = pd.DataFrame.from_records(records)
    if out_meta.exists():
        meta = pd.read_parquet(out_meta)
        meta = pd.concat([meta, new_meta], ignore_index=True)
    else:
        meta = new_meta
    meta.to_parquet(out_meta, index=False)

    # append FAISS
    index = _load_faiss()
    index = _append_to_index(index, vectors)
    _write_faiss(index)

    # persist model + manifest
    _save_model_info(OPENCLIP_MODEL, OPENCLIP_PRETRAINED)
    _save_manifest(manifest)

    return {
        "indexed_segments": int(total_segments),
        "indexed_videos": int(len(new_rows)),
        "skipped_videos": int(skipped),
        "rebuild": False,
    }

def _rebuild_all(videos, emb, window_sec, stride_sec, frames_per_window, df_current) -> dict:
    records, vectors, rows = [], [], []
    total_segments = 0

    for vp in tqdm(videos, desc="Rebuilding ALL videos"):
        segs, dur = _build_segments(vp, window_sec, stride_sec)
        n_segs = 0
        for (ts, te) in segs:
            frames = sample_frames(str(vp), ts, te, frames_per_window)
            if not frames:
                continue
            vec = emb.embed_images(frames).astype("float32")
            vectors.append(vec)
            records.append({"video_path": str(vp), "t_start": float(ts), "t_end": float(te)})
            n_segs += 1
        total_segments += n_segs
        file_hash = df_current.loc[df_current["video_path"] == str(vp.resolve()), "file_hash"].iloc[0]
        rows.append({
            "video_path": str(vp.resolve()),
            "file_hash": file_hash,
            "duration_sec": dur,
            "n_segments": n_segs,
            "model": OPENCLIP_MODEL,
            "pretrained": OPENCLIP_PRETRAINED
        })

    # overwrite outputs
    if total_segments == 0:
        if META.exists(): META.unlink()
        if FAISS_PATH.exists(): FAISS_PATH.unlink()
    else:
        import faiss
        vectors = np.vstack(vectors).astype("float32")
        pd.DataFrame.from_records(records).to_parquet(META, index=False)
        faiss_idx = _append_to_index(None, vectors)
        _write_faiss(faiss_idx)

    _save_model_info(OPENCLIP_MODEL, OPENCLIP_PRETRAINED)
    _save_manifest(pd.DataFrame(rows))
    return {"indexed_segments": int(total_segments), "indexed_videos": len(videos), "skipped_videos": 0, "rebuild": True}
