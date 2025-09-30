import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))  # add project root to sys.path

from src.api import ingest_new, search

# Index only NEW videos (skips duplicates automatically)
summary = ingest_new("data/videos", window_sec=8, stride_sec=4, frames_per_window=6)
print(summary)

# Text search over the indexed segments
df = search("a red car on the beach", k=10)
print(df.head(3))
