from pathlib import Path

import numpy as np

from turntable_scanner.reconstruction.fusion import backproject_depth_map, write_fused_geometry


def test_backproject_depth_map_uses_intrinsics_and_pose() -> None:
    depth = np.array([[2.0]], dtype=np.float32)
    conf = np.array([[1.0]], dtype=np.float32)
    mask = np.array([[255]], dtype=np.uint8)
    intrinsics = np.eye(3, dtype=np.float32)
    extrinsics = np.eye(4, dtype=np.float32)

    points = backproject_depth_map(
        depth=depth,
        conf=conf,
        mask=mask,
        intrinsics=intrinsics,
        extrinsics=extrinsics,
        min_confidence=0.1,
    )

    assert points.shape == (1, 3)
    assert np.allclose(points[0], [0.0, 0.0, 2.0])


def test_write_fused_geometry_outputs_point_cloud_and_mesh(tmp_path: Path) -> None:
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )

    result = write_fused_geometry(points=points, output_dir=tmp_path)

    assert result["point_cloud_path"].exists()
    assert result["mesh_path"].exists()
