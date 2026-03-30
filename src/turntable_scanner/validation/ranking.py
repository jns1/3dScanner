from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def _as_point_array(points: np.ndarray) -> np.ndarray:
    array = np.asarray(points, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"expected points with shape (n, 3), got {array.shape}")
    if len(array) == 0:
        raise ValueError("expected at least one point")
    return array


def sample_mesh_points(mesh_path: Path, n_points: int = 2048) -> np.ndarray:
    mesh = trimesh.load(mesh_path, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty:
        raise ValueError(f"could not sample mesh points from {mesh_path}")
    sampled, _ = trimesh.sample.sample_surface(mesh, n_points)
    return sampled.astype(np.float32)


def chamfer_distance(reference_points: np.ndarray, candidate_points: np.ndarray) -> float:
    reference = _as_point_array(reference_points)
    candidate = _as_point_array(candidate_points)
    reference_tree = cKDTree(reference)
    candidate_tree = cKDTree(candidate)
    candidate_to_reference, _ = reference_tree.query(candidate)
    reference_to_candidate, _ = candidate_tree.query(reference)
    return float(candidate_to_reference.mean() + reference_to_candidate.mean())


def rank_candidates(reference_points: np.ndarray, candidates: list[dict[str, object]]) -> list[dict[str, object]]:
    if not candidates:
        return []

    ranked: list[dict[str, object]] = []
    for candidate in candidates:
        try:
            candidate_points = sample_mesh_points(Path(candidate["stl_path"]))
        except Exception:
            continue
        enriched = dict(candidate)
        enriched["chamfer_distance"] = chamfer_distance(reference_points, candidate_points)
        ranked.append(enriched)
    return sorted(ranked, key=lambda item: float(item["chamfer_distance"]))
