import numpy as np

from turntable_scanner.validation.ranking import chamfer_distance


def test_chamfer_distance_prefers_closer_candidate() -> None:
    reference = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32)
    close = np.array([[0.0, 0.0, 0.0], [1.1, 1.0, 1.0]], dtype=np.float32)
    far = np.array([[10.0, 10.0, 10.0], [11.0, 11.0, 11.0]], dtype=np.float32)

    assert chamfer_distance(reference, close) < chamfer_distance(reference, far)
