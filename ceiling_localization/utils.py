from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch


def _is_ascii_path(path: Path) -> bool:
    try:
        str(path).encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def safe_imread_gray(path: Path) -> Optional[np.ndarray]:
    """Read grayscale image with Unicode path fallback."""
    path_str = str(path)
    if _is_ascii_path(path):
        img = cv2.imread(path_str, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            return img
    try:
        data = np.fromfile(path_str, dtype=np.uint8)
        if data.size == 0:
            return None
        img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        return img
    except Exception:
        return None


def image_to_tensor(image: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert uint8 grayscale image to torch tensor in [0,1], shape (1,1,H,W)."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.dtype != np.float32:
        image = image.astype(np.float32)
    image = image / 255.0
    tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).to(device)
    return tensor


def l2_normalize(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < eps:
        return np.zeros_like(vec)
    return vec / norm


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def resolve_path(root: Path, path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (root / p)
