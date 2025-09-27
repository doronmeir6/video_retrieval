# Video Retrieval Pipeline (Starter Kit)

A simple, engineering-focused video retrieval pipeline: ingest local videos, index temporal segments with CLIP embeddings, and retrieve top-k segments by text query. Includes a Gradio UI (bonus), FAISS index, and a demo notebook.

---

## Features
- Ingest & segment local videos (configurable window/stride).  
- Extract frame embeddings with OpenCLIP and average per segment.  
- Build a FAISS inner-product index (cosine on normalized vectors).  
- Search top-k segments by text; return video path + timestamps.  
- Demo Jupyter notebook + optional Gradio UI.  
- Dockerfile for quick run (bonus).  

---

## Setup Instructions

### Option A — Using Conda (Recommended)

1. **Create and activate environment**  
   ```bash
   conda create -n video_retrieval python=3.11
   conda activate video_retrieval
   ```

2. **Install dependencies**  
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation**  
   ```bash
   python -c "import torch, faiss, open_clip; print('Everything OK!')"
   ```

### Option B — Using venv
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Usage

### 1) Put Sample Videos
Drop a few small clips into:  
```
data/videos/
```
(Optionally use a subset of the [Video-MME dataset](https://huggingface.co/datasets/lmms-lab/Video-MME) from Hugging Face.)

### 2) Index Videos
```bash
python -c "from src.ingest import ingest_folder; ingest_folder()"
```

### 3) Search
```bash
python -c "from src.search import search_text; print(search_text('a brief explanation of Starry Night by Van Gogh', k=5))"
```

### 4) Run the Gradio UI (Bonus)
```bash
python ui/app.py
# Visit http://localhost:7860
```

### 5) Jupyter Notebook
Open `notebooks/video_retrieval_demo.ipynb` and run the cells in order.

---

## Docker (Bonus)

Build and run with Docker:
```bash
docker build -t video-retrieval .
docker run --rm -p 7860:7860 -v $(pwd)/data:/app/data video-retrieval
```

---

## Design Choices

- **Temporal windows** (default 10 s) with averaged image embeddings per window for speed/simplicity.  
- **OpenCLIP ViT-B/32 (openai)**: fast, widely available, decent for text↔image alignment.  
- **FAISS IndexFlatIP**: cosine similarity on L2-normalized vectors via inner product.  
- Lean dependencies; clear logging & error handling.

---

## Possible Improvements (Next Steps)

- ASR (e.g., Whisper) to index speech transcripts; hybrid text+vision retrieval.  
- Overlapping windows + cross-encoder re-ranking for precision.  
- Better metadata store (DuckDB/Parquet) and batch ingestion CLI.  
- Prometheus/Grafana metrics; per-query latency and memory.  
- Cloud-ready storage (S3) and ECS/EKS deployment examples.

---

## Folder Layout

```
video-retrieval/
  src/                 # core code
  data/videos/         # put your videos here
  data/index/          # faiss + metadata (generated)
  notebooks/           # demo notebook
  ui/                  # gradio app
  tests/               # tiny test
  Dockerfile
  README.md
  requirements.txt
```

---

## How It Works

**Ingest/Index** → scan `data/videos/`, cut videos into N-second windows, sample frames per window, compute CLIP embeddings and average per window. Store metadata (video_path, t_start, t_end) in Parquet and vectors in FAISS.

**Query** → encode text with the same CLIP model, search top-k by inner product (cosine on normalized vectors), return segments with scores.

**Display** → Notebook cells and a simple Gradio UI list results with timestamps.

---

## License

For assignment/demo purposes only.
