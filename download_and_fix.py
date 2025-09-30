#!/usr/bin/env python3
"""
download_and_fix.py  — download THEN immediately fix (no in-place overwrite)

WHAT THIS DOES
- Accepts inputs from:
  * --url <single URL>
  * --file urls.txt (one URL per line)
  * --from-hf --num N  (sample links from HF Video-MME)
  * --fix-folder <path> (also fix existing local videos, optional)

- For YouTube links, downloads a SINGLE progressive stream (no merge), so ffprobe is not required.
- Each downloaded file is IMMEDIATELY re-encoded ("fixed") into --out and (by default) the temporary
  downloaded file is removed after a successful fix.
- Existing local files from --fix-folder are also re-encoded into --out (never in-place).

KEY BEHAVIOR (requested):
- No “pre-existing pile” required: every URL that downloads gets fixed right away.
- No in-place overwrite: output goes to --out; if name collision, "_fixed" or a numeric suffix is used.

INSTALL
  pip install -U yt-dlp requests imageio[ffmpeg]
  (Optional but recommended: conda install -c conda-forge ffmpeg)

EXAMPLES
  # Download 5 from HF, fix each immediately into ./videos, delete temp on success
  python download_and_fix.py --from-hf --num 5 --out videos --height 720 --fps 30

  # Download from list AND fix existing videos under ./videos_in, output to ./videos_out
  python download_and_fix.py --file urls.txt --fix-folder videos_in --out videos_out --height 720 --fps 30

  # Fix only a local folder (recursive)
  python download_and_fix.py --fix-folder videos_in --out videos_out --height 720 --fps 30

  # Dry run (see what would be processed)
  python download_and_fix.py --file urls.txt --fix-folder videos_in --dry-run
"""

from __future__ import annotations

import argparse
import os
import ssl
import time
import subprocess
from pathlib import Path
from typing import Iterable, Optional, List, Tuple

import requests
import imageio_ffmpeg


# ----------------------------- Config -----------------------------

ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=lmms-lab%2FVideo-MME&config=videomme&split=test&offset=0&length=50"
)
TIMEOUT = 180  # seconds for direct HTTP downloads


# ----------------------------- Utils ------------------------------

def run(cmd: List[str]) -> int:
    """Run a subprocess command and stream output to console. Returns exit code."""
    print(">", " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="")
    return proc.wait()


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def iter_urls(file: Path) -> Iterable[str]:
    for line in file.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            yield s


def have_yt_dlp() -> bool:
    try:
        import yt_dlp  # noqa: F401
        return True
    except Exception:
        return False


def _collect_media_files(folder: Path, exts: tuple[str, ...]) -> list[Path]:
    """Find video files under folder recursively; return sorted unique list."""
    if not folder.exists():
        print(f"[warn] --fix-folder does not exist: {folder}")
        return []
    seen = set()
    out: list[Path] = []
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            rp = p.resolve()
            if rp not in seen:
                out.append(p)
                seen.add(rp)
    out.sort()
    return out


def _unique_out_path(dst_dir: Path, base_stem: str) -> Path:
    """
    Build a unique mp4 output path in dst_dir based on base_stem.
    If <base>.mp4 exists, try <base>_fixed.mp4, then <base>_fixed_1.mp4, _fixed_2.mp4, ...
    """
    cand = dst_dir / f"{base_stem}.mp4"
    if not cand.exists():
        return cand
    cand = dst_dir / f"{base_stem}_fixed.mp4"
    if not cand.exists():
        return cand
    i = 1
    while True:
        cand = dst_dir / f"{base_stem}_fixed_{i}.mp4"
        if not cand.exists():
            return cand
        i += 1


# ---------------------- HF rows API helpers -----------------------

def get_rows(insecure: bool = False) -> list[dict]:
    r = requests.get(ROWS_URL, timeout=60, verify=(not insecure))
    r.raise_for_status()
    data = r.json()
    rows = []
    for item in data.get("rows", []):
        row = item.get("row") or item
        if isinstance(row, dict):
            rows.append(row)
    return rows


def pick_links(rows: list[dict], limit: int) -> list[str]:
    """Pick up to `limit` links from rows (youtube_url/youtube_id/video/url)."""
    links: list[str] = []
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


# ----------------------------- Downloaders ------------------------

def download_direct(url: str, out_dir: Path, insecure: bool = False) -> Optional[Path]:
    """Direct HTTP(S) download to out_dir (temporary location)."""
    ensure_dir(out_dir)
    name = url.split("?")[0].split("/")[-1] or f"file_{int(time.time())}.mp4"
    dest = out_dir / name
    # NOTE: allow re-download overwrite for robustness (fresh content)
    try:
        print(f"[GET ] {url}")
        with requests.get(url, stream=True, timeout=TIMEOUT, verify=(not insecure)) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 16):
                    if chunk:
                        f.write(chunk)
        print(f"[ OK ] {dest}")
        return dest
    except Exception as e:
        print(f"[ERR ] direct failed: {e}")
        return None


def download_youtube(url: str, temp_dir: Path) -> Optional[Path]:
    """
    Download a YouTube URL into temp_dir as a single progressive file (no merge).
    This avoids requiring ffprobe/ffmpeg for muxing on Windows setups.
    """
    if not have_yt_dlp():
        print(f"[SKIP] yt-dlp not installed; cannot download YouTube: {url}")
        return None

    from yt_dlp import YoutubeDL
    ensure_dir(temp_dir)

    # Progressive-only: avoid merge completely (no need for ffprobe)
    ydl_opts = {
        "outtmpl": str(temp_dir / "%(id)s.%(ext)s"),
        # prefer mp4 progressive; fall back to any single-file stream
        "format": "b[ext=mp4]/b",
        "quiet": True,
        "noprogress": True,
    }

    try:
        print(f"[YTDL] {url} (progressive single-file)")
        with YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            vid_id = info.get("id")
            ext = info.get("ext", "mp4")
            cand = temp_dir / f"{vid_id}.{ext}"
            if cand.exists():
                return cand
            hits = list(temp_dir.glob(f"{vid_id}.*"))
            return hits[0] if hits else None
    except Exception as e:
        print(f"[ERR ] yt-dlp progressive failed: {e}")
        return None


# ----------------------------- Fix / Re-encode --------------------

def fix_one(src: Path, dst_dir: Path, fps: int, height: Optional[int]) -> Optional[Path]:
    """
    Re-encode `src` into `dst_dir` using H.264/AAC, constant framerate, yuv420p.
    Never write in-place: output path is always unique in dst_dir.
    """
    dst_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    base = src.stem
    dst = _unique_out_path(dst_dir, base)

    # Build video filter chain
    vf_parts = []
    if height is not None and height > 0:
        vf_parts.append(f"scale=-2:{height}")  # keep aspect ratio, width divisible by 2
    vf_parts.append("format=yuv420p")
    vf = ",".join(vf_parts)

    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "warning",
        "-hwaccel", "auto",
        "-fflags", "+genpts", "-err_detect", "ignore_err",
        "-i", str(src),
        "-map", "0:v:0", "-map", "0:a?",
        "-vf", vf,
        "-r", str(fps), "-fps_mode", "cfr",   # constant framerate
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-g", "60",                           # ~2s GOP @30fps
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        str(dst),
    ]
    print(f"[fix] {src.name} -> {dst.name} | fps={fps} vf={vf}")
    return dst if run(cmd) == 0 and dst.exists() else None


# ----------------------------- Pipeline ---------------------------

def _fix_path_list(paths: List[Path], out_dir: Path, fps: int, height: Optional[int],
                   dry_run: bool, delete_source: bool) -> Tuple[int, int]:
    """
    Fix a list of source paths immediately, counting ok/failed.
    If delete_source=True, remove the source after a successful fix (useful for temp downloads).
    """
    ok = bad = 0
    for src in paths:
        if dry_run:
            print(f"[dry-run] would fix: {src}")
            ok += 1
            continue
        out = fix_one(src, out_dir, fps=fps, height=height)
        if out is not None:
            ok += 1
            if delete_source:
                try:
                    src.unlink(missing_ok=True)
                except Exception as e:
                    print(f"[warn] could not delete temp source {src}: {e}")
        else:
            bad += 1
    return ok, bad


# ----------------------------- Main -------------------------------

def main():
    ap = argparse.ArgumentParser(description="Download and/or fix videos; each download is fixed immediately.")
    g = ap.add_mutually_exclusive_group(required=False)
    g.add_argument("--url", help="Single video URL (YouTube or direct).")
    g.add_argument("--file", type=Path, help="Text file with one URL per line.")

    ap.add_argument("--from-hf", action="store_true",
                    help="Download from HF Video-MME rows API.")
    ap.add_argument("--num", type=int, default=6,
                    help="How many links to pull from HF rows (default: 6).")

    ap.add_argument("--fix-folder", type=Path,
                    help="Additionally (or only) fix all existing videos under this folder (recursive).")

    ap.add_argument("--out", type=Path, default=Path("videos"),
                    help="Output folder for final MP4s (default: videos).")
    ap.add_argument("--temp", type=Path, default=Path("_tmp_downloads"),
                    help="Temporary download folder.")

    ap.add_argument("--fps", type=int, default=30,
                    help="Output FPS (default: 30).")
    ap.add_argument("--height", type=int, default=720,
                    help="Output height (e.g. 720). Keeps aspect ratio.")
    ap.add_argument("--insecure", action="store_true",
                    help="Disable TLS verification for requests (proxy workaround).")

    ap.add_argument("--dry-run", action="store_true",
                    help="List what would be processed, then exit.")
    ap.add_argument("--exts", type=str, default="mp4,mkv,webm,mov,m4v,avi",
                    help="Comma-separated extensions to scan in --fix-folder (default: mp4,mkv,webm,mov,m4v,avi)")

    # After-fix source cleanup policy:
    ap.add_argument("--keep-temp", action="store_true",
                    help="Keep temp downloaded files after successful fix (default: delete).")

    args = ap.parse_args()

    if args.insecure:
        os.environ["PYTHONHTTPSVERIFY"] = "0"
        ssl._create_default_https_context = ssl._create_unverified_context  # type: ignore

    ensure_dir(args.out)
    ensure_dir(args.temp)

    total_ok = total_bad = 0

    # ----------------- A) explicit --url -----------------
    if args.url:
        path = (
            download_youtube(args.url, args.temp)
            if ("youtu" in args.url)
            else download_direct(args.url, args.temp, insecure=args.insecure)
        )
        if path:
            print("[pipe] fixing the just-downloaded file...")
            ok, bad = _fix_path_list([path], args.out, fps=args.fps, height=args.height,
                                     dry_run=args.dry_run, delete_source=(not args.keep_temp))
            total_ok += ok; total_bad += bad

    # ----------------- B) explicit --file ----------------
    if args.file and args.file.exists():
        # process each URL one-by-one: download -> immediate fix
        for u in iter_urls(args.file):
            path = (
                download_youtube(u, args.temp)
                if ("youtu" in u)
                else download_direct(u, args.temp, insecure=args.insecure)
            )
            if path:
                print("[pipe] fixing the just-downloaded file...")
                ok, bad = _fix_path_list([path], args.out, fps=args.fps, height=args.height,
                                         dry_run=args.dry_run, delete_source=(not args.keep_temp))
                total_ok += ok; total_bad += bad

    # ----------------- C) HF rows (on-demand) -------------
    if args.from_hf:
        try:
            rows = get_rows(insecure=args.insecure)
            links = pick_links(rows, limit=max(1, args.num))
            print(f"[HF] downloading {len(links)} link(s)")
            for u in links:
                path = (
                    download_youtube(u, args.temp)
                    if ("youtu" in u)
                    else download_direct(u, args.temp, insecure=args.insecure)
                )
                if path:
                    print("[pipe] fixing the just-downloaded file...")
                    ok, bad = _fix_path_list([path], args.out, fps=args.fps, height=args.height,
                                             dry_run=args.dry_run, delete_source=(not args.keep_temp))
                    total_ok += ok; total_bad += bad
        except Exception as e:
            print("[HF] rows API failed:", e)

    # ----------------- D) Local folder fix ----------------
    if args.fix_folder:
        ext_tuple = tuple(f".{e.strip().lower()}" for e in args.exts.split(",") if e.strip())
        existing = _collect_media_files(args.fix_folder, ext_tuple)
        if existing:
            print(f"[fix-folder] found {len(existing)} file(s) under {args.fix_folder}:")
            for p in existing[:20]:
                print("   -", p)
            if len(existing) > 20:
                print(f"   ... and {len(existing)-20} more")
            ok, bad = _fix_path_list(existing, args.out, fps=args.fps, height=args.height,
                                     dry_run=args.dry_run, delete_source=False)  # never delete user's originals
            total_ok += ok; total_bad += bad
        else:
            print(f"[fix-folder] no media files with extensions {ext_tuple} under: {args.fix_folder}")

    # ----------------- Summary ---------------------------
    if total_ok == 0 and total_bad == 0:
        print("[info] nothing to process. Provide --url/--file or --from-hf/--fix-folder")
    else:
        print(f"[done] fixed={total_ok} failed={total_bad} out={args.out.resolve()}")


if __name__ == "__main__":
    main()
