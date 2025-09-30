from pathlib import Path

DATA_DIR = Path("data")
VIDEO_DIR = DATA_DIR / "videos"
INDEX_DIR = DATA_DIR / "index"
INDEX_DIR.mkdir(parents=True, exist_ok=True)

# windowing
WINDOW_SEC = 10
STRIDE_SEC = 10
FRAMES_PER_WINDOW = 6

# model

# config.py
from pathlib import Path
INDEX_DIR = str((Path(__file__).resolve().parent.parent / "data" / "index").resolve())
OPENCLIP_MODEL = "ViT-B-32-quickgelu"
OPENCLIP_PRETRAINED = "openai"


TOP_K = 5
