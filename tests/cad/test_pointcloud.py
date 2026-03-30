from pathlib import Path

import numpy as np

from turntable_scanner.cad.pointcloud import farthest_point_sample, normalize_points, prepare_backend_input


def test_normalize_points_centers_and_scales_into_unit_box() -> None:
    points = np.array(
        [
            [1.0, 2.0, 3.0],
            [5.0, 6.0, 7.0],
            [3.0, 4.0, 5.0],
        ],
        dtype=np.float32,
    )

    normalized = normalize_points(points)

    assert normalized.shape == points.shape
    assert np.allclose(normalized.mean(axis=0), [0.0, 0.0, 0.0], atol=1e-6)
    assert np.max(np.abs(normalized)) <= 0.5 + 1e-6


def test_farthest_point_sample_returns_requested_count_when_possible() -> None:
    points = np.array([[float(index), 0.0, 0.0] for index in range(5)], dtype=np.float32)

    sampled = farthest_point_sample(points, 3)

    assert sampled.shape == (3, 3)
    assert len({tuple(row) for row in sampled}) == 3
    assert all(any(np.array_equal(row, point) for point in points) for row in sampled)


def test_prepare_backend_input_samples_normalizes_and_saves_numpy_array(tmp_path: Path) -> None:
    points = np.array([[float(index), 0.0, 0.0] for index in range(8)], dtype=np.float32)
    output_path = tmp_path / "input_points.npy"

    result_path = prepare_backend_input(points, output_path, n_points=4)

    assert result_path == output_path
    assert result_path.exists()
    saved = np.load(result_path)
    assert saved.shape == (4, 3)
    assert np.max(np.abs(saved)) <= 0.5 + 1e-6
