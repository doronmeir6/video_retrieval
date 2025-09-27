# Architecture (High-Level)

**Flow:** Ingest → Index → Query → Retrieve → Display

- **Ingest/Index**: Scan `data/videos/`, cut videos into N‑second windows, sample frames per window, compute CLIP embeddings and average per window. Store metadata (video_path, t_start, t_end) in Parquet and vectors in FAISS.

- **Query**: Encode text with the same CLIP model, search top‑k by inner product (cosine on normalized vectors), return segments with scores.

- **Display**: Notebook cells and a simple Gradio UI list results with timestamps.


**Components**

- `src/models.py`: OpenCLIP loader + embedding functions.

- `src/utils_video.py`: duration & frame sampling.

- `src/ingest.py`: segmentation + indexing.

- `src/search.py`: query + top‑k retrieval.

- `ui/app.py`: Gradio UI tabs for ingest & search.


**Deploy (AWS example)**

- Containerize with provided Dockerfile.

- Store videos on EBS or S3 (mount or pre‑sync).

- Run as ECS service or EKS pod; expose `:7860` behind ALB.

- Persist FAISS index and Parquet in EBS/S3; add periodic batch jobs for ingestion.