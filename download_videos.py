#!/usr/bin/env python3
"""
Download 5–10 videos from lmms-lab/Video-MME using the datasets-server 'rows' API.
- No CLI args; just run:  python data/download_videos.py
- Bypasses SSL verification (verify=False) to survive corp proxies.
- Saves files to data/videos/

Requires:
    pip install requests yt-dlp
"""

from __future__ import annotations
import os, ssl, time, json
from pathlib import Path
import requests

# --- Disable TLS verification in this process (proxy workaround) ---
os.environ["PYTHONHTTPSVERIFY"] = "0"
ssl._create_default_https_context = ssl._create_unverified_context  # type: ignore

# Rows API endpoints (as in your screenshot)
SPLITS_URL = "https://datasets-server.huggingface.co/splits?dataset=lmms-lab%2FVideo-MME"
ROWS_URL   = "https://datasets-server.huggingface.co/rows?dataset=lmms-lab%2FVideo-MME&config=videomme&split=test&offset=0&length=50"
# You can switch split=test → validation/train if you want more variety.

OUT_DIR = Path(f"{os.getcwd()}/videos")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_VIDEOS = 8  # download 5–10
TIMEOUT = 180

def get_rows():
    """
    Fetch a small batch of rows from the datasets-server. Each 'row' is a dict
    with fields (often including YouTube IDs/URLs or a 'video' field).
    """
    r = requests.get(ROWS_URL, timeout=60, verify=False)
    r.raise_for_status()
    data = r.json()
    # Expected shape: {"rows":[{"row":{"col1":..., "video":..., "youtube_url":..., "youtube_id":...}}, ...]}
    rows = data.get("rows", [])
    # Flatten to plain dicts
    flat = []
    for item in rows:
        row = item.get("row") or item  # some servers may not nest under "row"
        if isinstance(row, dict):
            flat.append(row)
    return flat

def pick_links(rows, limit=MAX_VIDEOS):
    """
    Extract up to `limit` video links/IDs from the rows. We handle:
      - 'youtube_url' (full URL)
      - 'youtube_id'  (ID → turn into URL)
      - 'video' / 'url' fields (direct links)
    """
    links = []
    for r in rows:
        url = None
        if isinstance(r.get("youtube_url"), str) and r["youtube_url"].startswith("http"):
            url = r["youtube_url"]
        elif isinstance(r.get("youtube_id"), str) and len(r["youtube_id"]) > 3:
            url = f"https://www.youtube.com/watch?v={r['youtube_id']}"
        elif isinstance(r.get("video"), str) and r["video"].startswith("http"):
            url = r["video"]
        elif isinstance(r.get("url"), str) and r["url"].startswith("http"):
            url = r["url"]

        if url and url not in links:
            links.append(url)
        if len(links) >= limit:
            break
    return links

def download_direct(url: str) -> bool:
    """Download a direct media URL (mp4/webm) with requests (verify=False)."""
    name = url.split("?")[0].split("/")[-1] or f"file_{int(time.time())}.mp4"
    dest = OUT_DIR / name
    if dest.exists():
        print(f"[SKIP] exists: {dest}")
        return True
    try:
        print(f"[GET ] {url}")
        with requests.get(url, stream=True, timeout=TIMEOUT, verify=False) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 16):
                    if chunk:
                        f.write(chunk)
        print(f"[ OK ] {dest}")
        return True
    except Exception as e:
        print(f"[ERR ] direct failed: {e}")
        return False

def download_youtube(url: str) -> bool:
    """Download a YouTube URL using yt-dlp; skip gracefully if unavailable."""
    try:
        import yt_dlp  # lazy import
    except Exception:
        print(f"[SKIP] yt-dlp not installed; cannot download YouTube: {url}")
        return False

    try:
        ydl_opts = {
            "outtmpl": str(OUT_DIR / "%(id)s.%(ext)s"),
            "format": "mp4/bestvideo+bestaudio/best",
            "merge_output_format": "mp4",
            "quiet": True,
            "noprogress": True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            print(f"[YTDL] {url}")
            ydl.download([url])
        return True
    except Exception as e:
        print(f"[ERR ] yt-dlp failed: {e}")
        return False

def main():
    try:
        rows = get_rows()
    except Exception as e:
        print("[FAIL] rows API failed. Error:", e)
        print("       If the proxy blocks this too, paste 5–10 direct .mp4 links into code and skip API.")
        return

    links = pick_links(rows, limit=MAX_VIDEOS)
    if not links:
        print("[WARN] No links discovered in the rows. Dumping a sample row to inspect:")
        print(json.dumps(rows[0] if rows else {}, indent=2)[:2000])
        return

    print(f"[INFO] Found {len(links)} links. Downloading into {OUT_DIR} …")
    ok = 0
    for url in links:
        if "youtube.com" in url or "youtu.be" in url:
            ok += 1 if download_youtube(url) else 0
        else:
            ok += 1 if download_direct(url) else 0
    print(f"[DONE] Downloaded {ok} file(s)")

if __name__ == "__main__":
    main()
