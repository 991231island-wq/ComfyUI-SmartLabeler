from __future__ import annotations

import cv2
import numpy as np


def faded_source(rgb: np.ndarray, opacity: float = 0.16) -> np.ndarray:
    opacity = float(np.clip(opacity, 0.0, 1.0))
    return cv2.addWeighted(rgb, opacity, np.full_like(rgb, 255), 1.0 - opacity, 0)
