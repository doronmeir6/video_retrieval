# ========================
# Stage 1: Base image
# ========================
FROM mirror.gcr.io/library/python:3.10-slim

# Ensure UTF-8 encoding and no interactive installs
ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    KMP_DUPLICATE_LIB_OK=TRUE

# Install ffmpeg and system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg libglib2.0-0 libsm6 libxext6 libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# ========================
# Stage 2: Install project
# ========================
WORKDIR /app

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# (Optional) Install CUDA PyTorch version manually if needed:
# RUN pip install torch==2.3.1+cu118 torchvision==0.18.1+cu118 torchaudio==2.3.1+cu118 --index-url https://download.pytorch.org/whl/cu118

# Copy the full project into the container
COPY . .

# Create data directories (mounted volumes recommended)
RUN mkdir -p data/videos data/index

# ========================
# Stage 3: Expose and run
# ========================

# Gradio uses port 7860 by default
EXPOSE 7860

# Set entrypoint — this starts the Gradio UI automatically
CMD ["python", "app.py"]
