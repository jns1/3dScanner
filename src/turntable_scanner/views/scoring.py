from __future__ import annotations

import cv2
import numpy as np


def blur_score(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def brightness_score(frame: np.ndarray, min_brightness: float, max_brightness: float) -> float:
    mean_value = float(frame.mean())
    return 1.0 if min_brightness <= mean_value <= max_brightness else 0.0


def novelty_score(frame: np.ndarray, previous_frame: np.ndarray | None) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if previous_frame is None:
        return 1.0
    previous_gray = cv2.cvtColor(previous_frame, cv2.COLOR_BGR2GRAY)
    diff = np.mean(np.abs(gray.astype(np.float32) - previous_gray.astype(np.float32)))
    return float(diff / 255.0)
