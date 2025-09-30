# utils_video.py
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional
import numpy as np

# Try to import OpenCV first; fallback to PyAV if unavailable
try:
    import cv2
    _HAS_CV2 = True
except Exception:
    cv2 = None
    _HAS_CV2 = False

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    fmt = logging.Formatter("[%(levelname)s] %(name)s: %(message)s")
    handler.setFormatter(fmt)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


# =========================================================
# Public API
# =========================================================

def video_duration_sec(path: str | Path) -> float:
    """
    Returns the video duration in seconds.
    Tries OpenCV first; if it fails, falls back to PyAV.
    """
    path = str(path)

    # 1. Try OpenCV
    if _HAS_CV2:
        dur = _duration_with_cv2(path)
        if dur is not None and dur > 0:
            return dur
        logger.debug("OpenCV duration failed or returned zero, using PyAV fallback.")

    # 2. Try PyAV
    dur = _duration_with_pyav(path)
    if dur is None or dur <= 0:
        raise RuntimeError(f"Cannot read duration for video: {path}")
    return dur


def sample_frames(
    path: str | Path,
    t_start: float,
    t_end: float,
    num_frames: int
) -> List[np.ndarray]:
    """
    Samples `num_frames` uniformly spaced frames from the time range [t_start, t_end] in seconds.
    Returns a list of RGB numpy arrays (uint8).
    OpenCV is used first; if it fails or misses frames, PyAV fills in the missing ones.
    """
    path = str(path)
    if num_frames <= 0:
        return []

    # Get total duration for validation
    try:
        duration = video_duration_sec(path)
    except Exception as e:
        logger.error(f"Failed to get duration: {e}")
        return []

    t0 = max(0.0, float(t_start))
    t1 = min(float(t_end), float(duration))
    if not (t1 > t0):
        logger.warning(f"Invalid time range [{t_start}, {t_end}] for '{path}' (duration={duration}).")
        return []

    timestamps = _linspace_inclusive(t0, t1, num_frames)
    frames: List[np.ndarray] = []

    # 1. Try OpenCV
    if _HAS_CV2:
        try:
            cv2_frames = _sample_with_opencv(path, timestamps)
            frames.extend(cv2_frames)
        except Exception as e:
            logger.warning(f"OpenCV sampling failed for '{path}': {e}")

    # 2. Fallback to PyAV if OpenCV returned too few frames
    if len(frames) < num_frames:
        try:
            remaining = num_frames - len(frames)
            remaining_ts = timestamps[len(frames):] if frames else timestamps
            av_frames = _sample_with_pyav(path, remaining_ts)
            frames += av_frames
        except Exception as e:
            logger.error(f"PyAV sampling failed for '{path}': {e}")

    # 3. Pad with the last valid frame if some frames are missing
    if len(frames) < num_frames:
        logger.warning(f"Only {len(frames)}/{num_frames} frames extracted for '{path}'. Padding with last frame.")
        if frames:
            last = frames[-1]
            while len(frames) < num_frames:
                frames.append(last.copy())
        else:
            return []

    # 4. Trim excess frames if any
    return frames[:num_frames]


# =========================================================
# OpenCV implementation
# =========================================================

def _duration_with_cv2(path: str) -> Optional[float]:
    """Returns video duration in seconds using OpenCV."""
    try:
        cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG) if _HAS_CV2 else None
        if not cap or not cap.isOpened():
            return None
        fps = cap.get(cv2.CAP_PROP_FPS)
        n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        if fps and fps > 0 and n_frames and n_frames > 0:
            return float(n_frames / fps)
        return None
    except Exception:
        return None


def _sample_with_opencv(path: str, timestamps: List[float]) -> List[np.ndarray]:
    """
    Samples frames using OpenCV by seeking to the nearest timestamp.
    Returns a list of RGB frames as numpy arrays.
    """
    if not _HAS_CV2:
        return []

    frames: List[np.ndarray] = []
    cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        logger.debug(f"OpenCV could not open: {path}")
        return frames

    # Let FFmpeg handle threading
    try:
        cap.set(cv2.CAP_PROP_THREADS, 0)
    except Exception:
        pass

    for i, t in enumerate(timestamps):
        ok, frame = _read_frame_at_time_cv2(cap, t)
        if not ok or frame is None:
            logger.debug(f"OpenCV failed to read frame at t={t:.3f}s for '{path}' (index={i}).")
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()
    return frames


def _read_frame_at_time_cv2(cap, t: float) -> tuple[bool, Optional[np.ndarray]]:
    """
    Moves the video reader to timestamp `t` (seconds) and reads one frame.
    Retries up to 3 times in case of decode errors.
    """
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000.0)
    for _ in range(3):
        ok, frame = cap.read()
        if ok and frame is not None:
            return True, frame
    return False, None


# =========================================================
# PyAV implementation (fallback)
# =========================================================

def _duration_with_pyav(path: str) -> Optional[float]:
    """Returns video duration using PyAV."""
    try:
        import av
        with av.open(path) as container:
            if container.duration and container.duration > 0:
                return float(container.duration) / float(av.time_base)
            # fallback via stream
            streams = [s for s in container.streams if s.type == "video"]
            if not streams:
                return None
            s = streams[0]
            if s.duration and s.time_base:
                return float(s.duration * s.time_base)
        return None
    except Exception:
        return None


def _sample_with_pyav(path: str, timestamps: List[float]) -> List[np.ndarray]:
    """
    Samples frames at given timestamps using PyAV.
    For each timestamp, seeks to the nearest keyframe and decodes until reaching or passing that timestamp.
    Returns RGB numpy arrays.
    """
    import av

    frames: List[np.ndarray] = []
    with av.open(path) as container:
        stream = next((s for s in container.streams if s.type == "video"), None)
        if stream is None:
            logger.warning(f"No video stream found in '{path}'")
            return frames

        stream.thread_type = "AUTO"
        tb = float(stream.time_base) if stream.time_base else 1.0 / 90000.0

        for i, t in enumerate(timestamps):
            target = int(t / tb) if tb > 0 else int(t * 90000)
            try:
                container.seek(target, any_frame=False, stream=stream)
            except Exception as e:
                logger.debug(f"PyAV precise seek failed at t={t:.3f}s ({i}) for '{path}': {e}")
                try:
                    container.seek(target, any_frame=True, stream=stream)
                except Exception:
                    frames.append(None)
                    continue

            frame_nd = None
            decoded = 0
            for packet in container.demux(stream):
                for frm in packet.decode():
                    decoded += 1
                    pts_sec = float(frm.pts * tb) if frm.pts is not None else None
                    frame_nd = frm.to_rgb().to_ndarray()
                    if pts_sec is None or pts_sec >= t:
                        break
                if frame_nd is not None or decoded >= 48:
                    break

            if frame_nd is None:
                logger.debug(f"PyAV failed to decode frame near t={t:.3f}s for '{path}' (index={i}).")
            frames.append(frame_nd)

    # Fill missing frames (None) with duplicates of the last valid frame
    cleaned: List[np.ndarray] = []
    for fr in frames:
        if fr is None:
            if cleaned:
                cleaned.append(cleaned[-1].copy())
            else:
                continue
        else:
            cleaned.append(fr)

    # Pad missing frames
    if len(cleaned) < len(timestamps):
        if cleaned:
            last = cleaned[-1]
            while len(cleaned) < len(timestamps):
                cleaned.append(last.copy())
        else:
            return []

    return cleaned[:len(timestamps)]


# =========================================================
# Utility helpers
# =========================================================

def _linspace_inclusive(a: float, b: float, n: int) -> List[float]:
    """
    Generate n timestamps inside [a, b], but avoid the exact tail to
    minimize decode misses at the final timestamp.
    """
    if n == 1:
        return [float(min(b, max(a, b - 1e-3)))]
    # shrink the right edge slightly
    eps = max(1e-3, (b - a) * 1e-6)
    b_adj = max(a, b - eps)
    step = (b_adj - a) / float(max(n - 1, 1))
    return [float(a + i * step) for i in range(n)]
