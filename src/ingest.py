from pathlib import Path
import pandas as pd
from tqdm import tqdm
import numpy as np
from .config import VIDEO_DIR, INDEX_DIR, WINDOW_SEC, STRIDE_SEC, FRAMES_PER_WINDOW, OPENCLIP_MODEL, OPENCLIP_PRETRAINED
from .utils_video import video_duration_sec, sample_frames
from .models import ClipEmbedder

def build_segments(video_path: Path):
    dur = video_duration_sec(str(video_path))
    segs = []
    t = 0.0
    while t < dur:
        t_end = min(t + WINDOW_SEC, dur)
        segs.append((t, t_end))
        t += STRIDE_SEC
    return segs

def ingest_folder(folder: Path = VIDEO_DIR, out_meta: Path = INDEX_DIR/"meta.parquet"):
    emb = ClipEmbedder(OPENCLIP_MODEL, OPENCLIP_PRETRAINED)
    records = []
    vectors = []

    video_paths = sorted([p for p in Path(folder).glob("**/*") if p.suffix.lower() in {".mp4",".mov",".mkv",".avi"}])
    for vp in tqdm(video_paths, desc="Indexing videos"):
        segs = build_segments(vp)
        for (ts, te) in segs:
            frames = sample_frames(str(vp), ts, te, FRAMES_PER_WINDOW)
            if not frames:
                continue
            vec = emb.embed_images(frames)
            vectors.append(vec.astype("float32"))
            records.append({
                "video_path": str(vp.resolve()),
                "t_start": float(ts),
                "t_end": float(te)
            })

    if not records:
        raise RuntimeError("No segments were indexed. Make sure data/videos contains supported video files.")

    meta = pd.DataFrame(records)
    meta.to_parquet(out_meta, index=False)
    vectors = np.vstack(vectors).astype("float32")

    import faiss
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)   # cosine via inner product on normalized vectors
    index.add(vectors)
    faiss.write_index(index, str(INDEX_DIR/"faiss.index"))

    (INDEX_DIR/"model.json").write_text('{"model":"%s","pretrained":"%s"}' % (OPENCLIP_MODEL, OPENCLIP_PRETRAINED))
    print(f"Saved: {len(meta)} segments, index: {INDEX_DIR/'faiss.index'}")
