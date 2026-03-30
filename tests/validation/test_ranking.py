from pathlib import Path

import numpy as np

from turntable_scanner.validation import ranking
from turntable_scanner.validation.ranking import chamfer_distance, rank_candidates


def test_chamfer_distance_prefers_closer_candidate() -> None:
    reference = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32)
    close = np.array([[0.0, 0.0, 0.0], [1.1, 1.0, 1.0]], dtype=np.float32)
    far = np.array([[10.0, 10.0, 10.0], [11.0, 11.0, 11.0]], dtype=np.float32)

    assert chamfer_distance(reference, close) < chamfer_distance(reference, far)


def test_rank_candidates_sorts_by_chamfer_distance(
    monkeypatch,
    tmp_path: Path,
) -> None:
    candidate_a = tmp_path / "candidate_a.stl"
    candidate_b = tmp_path / "candidate_b.stl"
    candidate_a.write_text("a", encoding="utf-8")
    candidate_b.write_text("b", encoding="utf-8")

    def fake_sample_mesh_points(mesh_path: Path, n_points: int = 2048) -> np.ndarray:
        assert n_points == 2048
        if mesh_path == candidate_a:
            return np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.1]], dtype=np.float32)
        return np.array([[5.0, 5.0, 5.0], [6.0, 6.0, 6.0]], dtype=np.float32)

    monkeypatch.setattr(ranking, "sample_mesh_points", fake_sample_mesh_points)

    reference = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32)
    ranked = rank_candidates(
        reference_points=reference,
        candidates=[
            {"backend": "far", "stl_path": candidate_b},
            {"backend": "close", "stl_path": candidate_a},
        ],
    )

    assert [item["backend"] for item in ranked] == ["close", "far"]
    assert ranked[0]["chamfer_distance"] < ranked[1]["chamfer_distance"]
