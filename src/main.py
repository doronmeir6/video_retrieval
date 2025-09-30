import sys, os
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(__file__)))  # add project root to sys.path

from src.api import ingest_new, search
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Index only NEW videos (skips duplicates automatically)
project_root = Path(__file__).resolve().parent.parent

summary = ingest_new(f"{project_root}/videos", window_sec=8, stride_sec=4, frames_per_window=6)
print(summary)

# Text search over the indexed segments
df = search("a red car", k=3)
from pathlib import Path
df["movie_name"] = df["video_path"].apply(lambda p: Path(p).stem)
print(df[["movie_name", "t_start", "t_end", "score"]])

# print(df.head(3))
df = search("a brief explanation of Starry Night by Van Gogh", k=3)
df["movie_name"] = df["video_path"].apply(lambda p: Path(p).stem)
print(df[["movie_name", "t_start", "t_end", "score"]])

df = search("a tablet", k=3)
df["movie_name"] = df["video_path"].apply(lambda p: Path(p).stem)
print(df[["movie_name", "t_start", "t_end", "score"]])