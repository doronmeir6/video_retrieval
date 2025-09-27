import pandas as pd
import numpy as np
from pathlib import Path
from .config import INDEX_DIR, TOP_K, OPENCLIP_MODEL, OPENCLIP_PRETRAINED
from .models import ClipEmbedder

def load_index():
    import faiss
    index = faiss.read_index(str(INDEX_DIR/"faiss.index"))
    meta = pd.read_parquet(INDEX_DIR/"meta.parquet")
    return index, meta

def search_text(query: str, k: int = TOP_K):
    emb = ClipEmbedder(OPENCLIP_MODEL, OPENCLIP_PRETRAINED)
    q = emb.embed_text(query).astype("float32")[None, :]
    index, meta = load_index()
    sims, ids = index.search(q, k)
    ids = ids[0]
    sims = sims[0]
    results = meta.iloc[ids].copy()
    results["score"] = sims
    return results.sort_values("score", ascending=False).reset_index(drop=True)
