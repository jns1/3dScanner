import json
from pathlib import Path

import numpy as np

from turntable_scanner.artifacts import ScanPaths
from turntable_scanner.pipeline import run_vertical_slice, write_failure_summary
from turntable_scanner.settings import PipelineSettings


def test_write_failure_summary_creates_mesh_only_result(tmp_path: Path) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    scan_paths.ensure()
    mesh_path = scan_paths.reconstruction_dir / "fused_mesh.ply"
    mesh_path.write_text("mesh placeholder", encoding="utf-8")

    summary_path = write_failure_summary(
        scan_paths=scan_paths,
        reason="both backends failed validation",
        mesh_path=mesh_path,
    )

    payload = summary_path.read_text(encoding="utf-8")
    assert "mesh_only" in payload
    assert "both backends failed validation" in payload


def test_run_vertical_slice_writes_mesh_only_summary_when_candidates_fail(
    monkeypatch,
    tmp_path: Path,
) -> None:
    mesh_path = tmp_path / "mesh.ply"
    mesh_path.write_text("mesh placeholder", encoding="utf-8")

    def fake_record_scan(*args, **kwargs) -> None:
        return None

    def fake_select_views_from_video(*args, **kwargs) -> list[dict[str, object]]:
        return []

    def fake_segment_selected_views(scan_paths, settings) -> list[dict[str, object]]:
        records = [
            {
                "frame_path": str(scan_paths.selected_views_dir / "selected" / "frame_0000.png"),
                "mask_path": str(scan_paths.segmented_dir / "masks" / "frame_0000.png"),
                "masked_path": str(scan_paths.segmented_dir / "masked" / "frame_0000.png"),
                "is_valid": True,
                "bbox": [0, 0, 3, 3],
            }
        ]
        scan_paths.segmented_dir.mkdir(parents=True, exist_ok=True)
        (scan_paths.segmented_dir / "segmentation_manifest.json").write_text(
            json.dumps(records, indent=2),
            encoding="utf-8",
        )
        mask_dir = scan_paths.segmented_dir / "masks"
        masked_dir = scan_paths.segmented_dir / "masked"
        mask_dir.mkdir(parents=True, exist_ok=True)
        masked_dir.mkdir(parents=True, exist_ok=True)
        (mask_dir / "frame_0000.png").write_bytes(b"mask")
        (masked_dir / "frame_0000.png").write_bytes(b"rgb")
        return records

    monkeypatch.setattr("turntable_scanner.pipeline.record_scan", fake_record_scan)
    monkeypatch.setattr("turntable_scanner.pipeline.select_views_from_video", fake_select_views_from_video)
    monkeypatch.setattr("turntable_scanner.pipeline.segment_selected_views", fake_segment_selected_views)
    monkeypatch.setattr("turntable_scanner.pipeline.run_da3", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "turntable_scanner.pipeline.load_da3_prediction",
        lambda _output_dir: {
            "depth": np.array([np.ones((4, 4), dtype=np.float32)]),
            "conf": np.array([np.ones((4, 4), dtype=np.float32)]),
            "intrinsics": np.array([np.eye(3, dtype=np.float32)]),
            "extrinsics": np.array([np.eye(4, dtype=np.float32)]),
        },
    )
    monkeypatch.setattr(
        "turntable_scanner.pipeline.load_reconstruction_masks",
        lambda _records: [np.full((4, 4), 255, dtype=np.uint8)],
    )
    monkeypatch.setattr(
        "turntable_scanner.pipeline.fuse_prediction",
        lambda **_kwargs: np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
    )
    monkeypatch.setattr(
        "turntable_scanner.pipeline.write_fused_geometry",
        lambda points, output_dir: {
            "point_cloud_path": output_dir / "fused_cloud.ply",
            "mesh_path": mesh_path,
        },
    )
    monkeypatch.setattr(
        "turntable_scanner.pipeline.prepare_backend_input",
        lambda points, output_path, n_points=256: output_path,
    )

    def fake_run_backend(backend_name, command, input_points, output_dir):
        output_dir.mkdir(parents=True, exist_ok=True)
        candidate_path = output_dir / "candidate_001.py"
        candidate_path.write_text("result = 1\n", encoding="utf-8")
        return output_dir

    monkeypatch.setattr("turntable_scanner.pipeline.run_backend", fake_run_backend)
    monkeypatch.setattr(
        "turntable_scanner.pipeline.execute_candidate",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("candidate failed")),
    )

    summary_path = run_vertical_slice(
        scan_id="scan-001",
        settings=PipelineSettings(scans_root=tmp_path),
    )

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["status"] == "mesh_only"
    assert payload["reason"] == "both backends failed validation"
    assert payload["mesh_path"] == str(mesh_path)
