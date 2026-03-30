from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d


def backproject_depth_map(
    depth: np.ndarray,
    conf: np.ndarray,
    mask: np.ndarray,
    intrinsics: np.ndarray,
    extrinsics: np.ndarray,
    min_confidence: float,
) -> np.ndarray:
    valid = (depth > 0) & (conf >= min_confidence) & (mask > 0)
    ys, xs = np.where(valid)
    if len(xs) == 0:
        return np.empty((0, 3), dtype=np.float32)

    pixels = np.stack([xs, ys, np.ones_like(xs)], axis=1).astype(np.float32)
    camera_points = (np.linalg.inv(intrinsics) @ pixels.T).T * depth[ys, xs][:, None]

    if extrinsics.shape == (3, 4):
        extrinsic_4x4 = np.vstack([extrinsics, np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)])
    else:
        extrinsic_4x4 = extrinsics

    world_from_camera = np.linalg.inv(extrinsic_4x4)
    hom = np.concatenate([camera_points, np.ones((camera_points.shape[0], 1), dtype=np.float32)], axis=1)
    world_points = (world_from_camera @ hom.T).T[:, :3]
    return world_points.astype(np.float32)


def fuse_prediction(
    prediction: dict[str, np.ndarray],
    masks: list[np.ndarray],
    min_confidence: float = 0.1,
) -> np.ndarray:
    if prediction["depth"].shape[0] != len(masks):
        raise RuntimeError(
            "DA3 prediction frame count does not match the number of segmentation masks"
        )

    fused: list[np.ndarray] = []
    for index in range(prediction["depth"].shape[0]):
        points = backproject_depth_map(
            depth=prediction["depth"][index],
            conf=prediction["conf"][index],
            mask=masks[index],
            intrinsics=prediction["intrinsics"][index],
            extrinsics=prediction["extrinsics"][index],
            min_confidence=min_confidence,
        )
        if len(points):
            fused.append(points)
    if not fused:
        return np.empty((0, 3), dtype=np.float32)
    return np.concatenate(fused, axis=0)


def write_fused_geometry(points: np.ndarray, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    point_cloud_path = output_dir / "fused_cloud.ply"
    mesh_path = output_dir / "fused_mesh.ply"

    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    point_cloud = point_cloud.voxel_down_sample(voxel_size=0.01)
    if not o3d.io.write_point_cloud(str(point_cloud_path), point_cloud):
        raise RuntimeError(f"could not write point cloud to {point_cloud_path}")
    if not point_cloud_path.exists():
        raise RuntimeError(f"point cloud write did not create {point_cloud_path}")

    mesh = o3d.geometry.TriangleMesh()
    if len(point_cloud.points) >= 4:
        try:
            mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(point_cloud, alpha=0.1)
        except RuntimeError:
            try:
                mesh, _ = point_cloud.compute_convex_hull()
            except RuntimeError:
                mesh = o3d.geometry.TriangleMesh()
    else:
        try:
            mesh, _ = point_cloud.compute_convex_hull()
        except RuntimeError:
            mesh = o3d.geometry.TriangleMesh()
    mesh.compute_vertex_normals()
    if not o3d.io.write_triangle_mesh(str(mesh_path), mesh):
        raise RuntimeError(f"could not write mesh to {mesh_path}")
    if not mesh_path.exists():
        raise RuntimeError(f"mesh write did not create {mesh_path}")

    return {"point_cloud_path": point_cloud_path, "mesh_path": mesh_path}
