import os
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


def read_image_with_unicode(path: str) -> Optional[np.ndarray]:
    """
    Robust imread for Windows paths containing unicode characters.
    Returns BGR image (cv2 default) or None.
    """
    try:
        stream = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(stream, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        print(f"Error reading image {path}: {e}")
        return None


def write_image_with_unicode(path: str, img: np.ndarray, jpg_quality: int = 95) -> bool:
    """
    Robust imwrite for Windows unicode paths.
    Chooses encoding based on file extension.
    """
    try:
        path = str(path)
        ext = os.path.splitext(path)[1].lower()

        if ext in (".jpg", ".jpeg"):
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpg_quality)])
        elif ext in (".tif", ".tiff"):
            ok, buf = cv2.imencode(".tiff", img)
        else:
            ok, buf = cv2.imencode(".png", img)

        if not ok:
            return False

        buf.tofile(path)
        return True
    except Exception as e:
        print(f"Error writing image {path}: {e}")
        return False


def ensure_dir(path: str) -> bool:
    """Create directory if missing. Returns True if ready."""
    try:
        os.makedirs(path, exist_ok=True)
        return True
    except Exception as e:
        print(f"Error creating directory {path}: {e}")
        return False


def list_images(folder: str, exts: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".tif", ".tiff")) -> List[str]:
    """
    List image files in a folder (non-recursive), sorted.
    """
    try:
        p = Path(folder)
        if not p.exists() or not p.is_dir():
            return []
        files = [str(x) for x in p.iterdir() if x.is_file() and x.suffix.lower() in exts]
        files.sort()
        return files
    except Exception as e:
        print(f"Error listing images in {folder}: {e}")
        return []


def safe_abspath(path: str) -> str:
    """Return an absolute, expanded path (handles ~ and env vars)."""
    try:
        return str(Path(os.path.expandvars(os.path.expanduser(path))).resolve())
    except Exception:
        return path
