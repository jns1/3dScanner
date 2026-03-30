from pathlib import Path

import numpy as np
import pytest

from turntable_scanner.validation import ranking
from turntable_scanner.validation.ranking import chamfer_distance, rank_candidates


def test_chamfer_distance_prefers_closer_candidate() -> None:
    reference = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32)
    close = np.array([[0.0, 0.0, 0.0], [1.1, 1.0, 1.0]], dtype=np.float32)
    far = np.array([[10.0, 10.0, 10.0], [11.0, 11.0, 11.0]], dtype=np.float32)

    assert chamfer_distance(reference, close) < chamfer_distance(reference, far)


def test_rank_candidates_skips_invalid_candidate_meshes(monkeypatch, tmp_path: Path) -> None:
    good_candidate = tmp_path / "good.stl"
    bad_candidate = tmp_path / "bad.stl"
    good_candidate.write_text("good", encoding="utf-8")
    bad_candidate.write_text("bad", encoding="utf-8")

    def fake_sample_mesh_points(mesh_path: Path, n_points: int = 2048) -> np.ndarray:
        assert n_points == 2048
        if mesh_path == bad_candidate:
            raise ValueError("bad mesh")
        return np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32)

    monkeypatch.setattr(ranking, "sample_mesh_points", fake_sample_mesh_points)

    ranked = rank_candidates(
        reference_points=np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32),
        candidates=[
            {"backend": "bad", "stl_path": bad_candidate},
            {"backend": "good", "stl_path": good_candidate},
        ],
    )

    assert [item["backend"] for item in ranked] == ["good"]
