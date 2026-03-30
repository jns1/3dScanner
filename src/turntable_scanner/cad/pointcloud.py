from __future__ import annotations

from pathlib import Path

import numpy as np


def _as_point_array(points: np.ndarray) -> np.ndarray:
    array = np.asarray(points, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"expected points with shape (n, 3), got {array.shape}")
    return array


def normalize_points(points: np.ndarray) -> np.ndarray:
    array = _as_point_array(points)
    if len(array) == 0:
        return array.copy()

    minimum = array.min(axis=0)
    maximum = array.max(axis=0)
    extent = maximum - minimum
    scale = float(np.max(extent))
    if scale == 0.0:
        return np.zeros_like(array)
    center = (minimum + maximum) / 2.0
    return ((array - center) / scale).astype(np.float32)


def farthest_point_sample(points: np.ndarray, n_points: int) -> np.ndarray:
    array = _as_point_array(points)
    if n_points <= 0:
        raise ValueError("n_points must be greater than 0")
    if len(array) == 0:
        return array.copy()
    if n_points >= len(array):
        return array.copy()

    selected_indices = np.empty(n_points, dtype=np.int64)
    selected_indices[0] = 0
    distances = np.linalg.norm(array - array[0], axis=1)
    distances[0] = -1.0

    for index in range(1, n_points):
        farthest_index = int(np.argmax(distances))
        selected_indices[index] = farthest_index
        candidate_distances = np.linalg.norm(array - array[farthest_index], axis=1)
        distances = np.minimum(distances, candidate_distances)
        distances[selected_indices[: index + 1]] = -1.0

    return array[selected_indices].copy()


def prepare_backend_input(points: np.ndarray, output_path: Path, n_points: int = 256) -> Path:
    sampled = farthest_point_sample(points, n_points=n_points)
    normalized = normalize_points(sampled)
    path = Path(output_path)
    if path.suffix != ".npy":
        path = path.with_suffix(".npy")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, normalized.astype(np.float32))
    return path
