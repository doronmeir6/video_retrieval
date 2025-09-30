# 🎬 Video Retrieval System
A simple, engineering-focused video retrieval pipeline: ingest videos from a local `videos/` folder or automatically downloaded sources, index temporal segments with CLIP embeddings, and retrieve top-k segments by text query. Includes a Gradio UI, FAISS index, and a demo notebook.

---

## Features
- Automatically **download & normalize** videos (Hugging Face or YouTube).  
- Ingest & segment local videos (`videos/` folder).  
- Extract frame embeddings with OpenCLIP and average per segment.  
- Build a FAISS inner-product index (cosine on normalized vectors).  
- Search top-k segments by text query (with timestamps and playback).  
- Includes demo Jupyter notebook + optional Gradio UI.  
- Docker & Docker Compose for quick CPU/GPU runs.  

---

## Setup Instructions

### Option A — Using Conda (Recommended)
```bash
conda create -n video_retrieval python=3.10 -y
conda activate video_retrieval
pip install -r requirements.txt
```

### Option B — Using venv
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> Ensure `ffmpeg` is installed and on PATH (`ffmpeg -version` should work).

---

## 🚀 Usage

### 1️⃣ Download and Fix Videos
Automatically download and normalize sample videos:
```bash
python download_and_fix.py --from-hf --num 6 --out videos --height 720 --fps 30
```

**Flags**
- `--from-hf`: pull sample videos from a Hugging Face dataset  
- `--num`: number of clips to download  
- `--out`: target folder (use `videos/`)  
- `--height`: resize to 720p  
- `--fps`: normalize frame rate (default 30 FPS)  

Result: normalized MP4 clips saved to `videos/`.

---

### 2️⃣ Index Videos
```bash
python -c "from src.ingest import ingest_folder; ingest_folder('videos')"
```

### 3️⃣ Search by Text
```bash
python -c "from src.search import search_text; print(search_text('a brief explanation of Starry Night by Van Gogh', k=5))"
```

### 4️⃣ Run the Gradio UI
```bash
python ui/app.py
# open http://localhost:7860
```
In the UI:
- Choose folder → `videos`  
- Configure model, fps, window, and stride  
- Click **Build Index**  
- Type a text query → get **Top-k results with timestamps and playback**

---

## 📘 Jupyter Notebook
Open:
```
notebooks/video_retrieval_demo.ipynb
```
Run cells in order to see the full pipeline: ingest → embed → index → search → visualize.

---

## 🧱 Architecture Overview

### ASCII Diagram
```
Download --> Fix/Normalize --> Segment --> Embedding --> Index --> UI --> Search
      |            |                |             |          |         |
      v            v                v             v          v         v
  raw videos   cleaned clips   video windows     vectors   FAISS idx   results
```

### Mermaid Diagram
```mermaid
flowchart LR
    A[Download] --> B[Fix / Normalize]
    B --> C[Segment]
    C --> D[Embedding]
    D --> E[Index]
    E --> F[UI]
    F --> G[Search]

    A --- A1[(raw videos)]
    B --- B1[(clean clips)]
    C --- C1[(video windows)]
    D --- D1[(vectors)]
    E --- E1[(FAISS index)]
    G --- G1[(results)]
```

📄 For deeper details, see [ARCHITECTURE.md](ARCHITECTURE.md)

---

## 🧰 Docker

### Build the Image
```bash
docker build -t video-retrieval .
```

### Run (CPU)
```bash
docker run --rm -p 7860:7860 -v $(pwd)/videos:/app/videos video-retrieval
```

### Docker Compose
```bash
docker-compose up --build --profile cpu
# or GPU mode
docker-compose up --build --profile gpu
```

Stop containers:
```bash
docker compose down
```

---

## 🧩 Design Choices
- Temporal windows (default 10 s) with averaged embeddings.  
- OpenCLIP ViT-B/32 for robust multimodal alignment.  
- FAISS IndexFlatIP (cosine on normalized vectors).  
- Lightweight code, clear logs, minimal dependencies.  

---

## 🪜 Troubleshooting
| Issue | Solution |
|-------|-----------|
| `ffmpeg not found` | Install via your OS package manager. |
| Index empty | Ensure valid clips in `videos/` (normalized or downloaded). |
| No search results | Try adjusting FPS or stride, or switch FAISS metric (IP/L2). |
| GPU not used | Install CUDA-compatible PyTorch build. |
| UI won’t open | Check that port 7860 isn’t blocked or in use. |

---

## 📁 Folder Layout
```
video-retrieval/
  src/               # core code
  videos/            # video input directory
  data/index/        # generated FAISS index + metadata
  notebooks/         # demo notebook
  ui/                # Gradio app
  scripts/           # download/fix helpers
  Dockerfile
  README.md
  ARCHITECTURE.md
  requirements.txt
```

---

## ⚙️ How It Works
**Ingest/Index** → scan `videos/`, split into windows, sample frames, compute CLIP embeddings, and store vectors in FAISS.  
**Query** → encode text → retrieve top-k similar segments.  
**Display** → render results with timestamps in the notebook or Gradio UI.

---
