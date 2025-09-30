# Video Retrieval — Architecture (Markdown, with arrows)

> End-to-end flow of the system with clear arrowed stages and block explanations.

---

## 1) Pipeline — ASCII arrows (always renders)
```
Download --> Fix/Normalize --> Segment --> Embedding --> Index --> UI --> Search
      |            |                |             |          |         |
      v            v                v             v          v         v
  data/raw     data/clean     video windows     vectors   FAISS idx   results
```

### One-liner to download + normalize (script)
```bash
python download_and_fix.py --from-hf --num 6 --out videos --height 720 --fps 30
```

---

## 2) Mermaid diagram (renders on GitHub/GitLab/VS Code)
```mermaid
flowchart LR
    A[Download] --> B[Fix / Normalize]
    B --> C[Segment]
    C --> D[Embedding]
    D --> E[Index]
    E --> F[UI]
    F --> G[Search]

    A --- A1[(data/raw)]
    B --- B1[(data/clean)]
    C --- C1[(video windows)]
    D --- D1[(vectors)]
    E --- E1[(FAISS index)]
    G --- G1[(results)]
```


---

## 3) Blocks (what each stage does)

### Block 1 — Download
- Source videos from YouTube/HF/local.- Recommended: `yt-dlp` or the script shown above.- Output: `data/raw/` (structured folders, sidecar metadata).

### Block 2 — Fix / Normalize
- Standardize container/codec (H.264/AAC), FPS, and resolution.- Can run inside the script or via `scripts/fix_videos.py`.- Output: `data/clean/` + `fix_report.json`.

### Block 3 — Segment
- Split normalized videos into **N‑second windows** (e.g., 10s) with stride (e.g., 2s).- Purpose: time‑localized retrieval and efficient embedding.

### Block 4 — Embedding
- Sample frames (e.g., 1 FPS), compute OpenCLIP embeddings per frame, **average per window**.- Text encoder from the same model enables cross‑modal search.

### Block 5 — Index
- Build FAISS index (IP/L2) and persist to `data/index/faiss.index` with `meta.json`.- Metadata maps vectors → (video_path, start_ts, end_ts).

### Block 6 — UI
- Gradio/FastAPI UI for **Build Index** and **Search**.- Shows progress, logs, and lets you **jump to timestamps**.

### Block 7 — Search
- Encode text query with CLIP text encoder → FAISS **top‑k**.- Returns segments with path, timestamps, score.- Notebook and UI both support querying.

---

## 4) Quick UI Usage
1. Run the UI:
   ```bash
   python ui/app.py
   # http://localhost:7860
   ```
2. Ingest folder (e.g., `data/clean` or `videos`).3. Choose model/FPS/window/metric → **Build Index**.4. Type a text query → **Top‑k segments** with timestamps + playback.

---

## 5) Troubleshooting (short)
- **ffmpeg not found** → install and ensure on PATH.- **Empty index / no results** → verify cleaned clips exist; adjust FPS/window/metric.- **GPU not used** → install correct PyTorch build; CPU is fine for small demos.

---

*This architecture file is Markdown‑native, portable, and safe for any README/Docs site. Keep both the ASCII and Mermaid diagrams to cover all renderers.*
