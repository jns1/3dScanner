import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import open3d as o3d
from typer.testing import CliRunner

from turntable_scanner.cli import app
from turntable_scanner.artifacts import ScanPaths


def test_help_lists_all_top_level_commands() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    for command_name in (
        "capture",
        "select-views",
        "segment",
        "reconstruct",
        "generate-cad",
        "validate",
        "run-pipeline",
    ):
        assert command_name in result.stdout


def test_capture_command_emits_video_path(monkeypatch, tmp_path) -> None:
    expected_path = tmp_path / "scan-001" / "capture" / "raw.mp4"

    def fake_record_scan(scan_paths, settings):
        assert scan_paths.scan_id == "scan-001"
        return {"video_path": str(expected_path)}

    monkeypatch.setattr("turntable_scanner.cli.record_scan", fake_record_scan)

    runner = CliRunner()
    result = runner.invoke(app, ["capture", "scan-001", "--scans-root", str(tmp_path)])

    assert result.exit_code == 0
    assert result.stdout.strip() == str(expected_path)


def test_select_views_command_invokes_selection_and_emits_count(monkeypatch, tmp_path) -> None:
    expected_selected = [{"capture_index": 0}, {"capture_index": 2}]

    def fake_select_views_from_video(scan_paths, settings):
        assert scan_paths.scan_id == "scan-001"
        assert scan_paths.scan_dir == tmp_path / "scan-001"
        assert settings.sample_stride == 2
        assert settings.max_frames == 3
        assert settings.min_blur_score == 12.5
        assert settings.min_novelty_score == 0.25
        return expected_selected

    monkeypatch.setattr("turntable_scanner.cli.select_views_from_video", fake_select_views_from_video)

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "select-views",
            "scan-001",
            "--scans-root",
            str(tmp_path),
            "--sample-stride",
            "2",
            "--max-frames",
            "3",
            "--min-blur-score",
            "12.5",
            "--min-novelty-score",
            "0.25",
        ],
    )

    assert result.exit_code == 0
    assert result.stdout.strip() == "2"


def test_select_views_command_rejects_invalid_sample_stride(tmp_path) -> None:
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "select-views",
            "scan-001",
            "--scans-root",
            str(tmp_path),
            "--sample-stride",
            "0",
        ],
    )

    assert result.exit_code != 0
    assert "Invalid value:" in result.output
    assert "sample_stride must be greater than 0" in result.output
    assert "Traceback" not in result.output


def test_segment_command_invokes_segmentation_and_emits_valid_count(monkeypatch, tmp_path) -> None:
    expected_records = [{"is_valid": True}, {"is_valid": False}]

    def fake_segment_selected_views(scan_paths, settings):
        assert scan_paths.scan_id == "scan-001"
        assert scan_paths.scan_dir == tmp_path / "scan-001"
        assert settings.difference_threshold == 20
        assert settings.min_mask_area_ratio == 0.05
        assert settings.crop_padding_px == 8
        return expected_records

    monkeypatch.setattr("turntable_scanner.cli.segment_selected_views", fake_segment_selected_views)

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "segment",
            "scan-001",
            "--scans-root",
            str(tmp_path),
            "--difference-threshold",
            "20",
            "--min-mask-area-ratio",
            "0.05",
            "--crop-padding-px",
            "8",
        ],
    )

    assert result.exit_code == 0
    assert result.stdout.strip() == "1"


def _write_segmentation_manifest(scan_paths: ScanPaths, records: list[dict[str, object]]) -> None:
    scan_paths.segmented_dir.mkdir(parents=True, exist_ok=True)
    (scan_paths.segmented_dir / "segmentation_manifest.json").write_text(
        json.dumps(records, indent=2),
        encoding="utf-8",
    )


def _write_mask(path: Path, value: int = 255) -> None:
    mask = np.full((4, 4), value, dtype=np.uint8)
    assert cv2.imwrite(str(path), mask)


def test_reconstruct_command_wires_manifest_order_and_outputs_path(monkeypatch, tmp_path) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    records = [
        {
            "frame_path": str(scan_paths.selected_views_dir / "selected" / "frame_0000.png"),
            "mask_path": str(scan_paths.segmented_dir / "masks" / "frame_0000.png"),
            "masked_path": str(scan_paths.segmented_dir / "masked" / "frame_0000.png"),
            "is_valid": True,
            "bbox": [0, 0, 3, 3],
        },
        {
            "frame_path": str(scan_paths.selected_views_dir / "selected" / "frame_0001.png"),
            "mask_path": str(scan_paths.segmented_dir / "masks" / "frame_0001.png"),
            "masked_path": str(scan_paths.segmented_dir / "masked" / "frame_0001.png"),
            "is_valid": False,
            "bbox": [0, 0, 3, 3],
        },
    ]
    _write_segmentation_manifest(scan_paths, records)
    mask_dir = scan_paths.segmented_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    _write_mask(mask_dir / "frame_0000.png", value=255)
    _write_mask(mask_dir / "frame_0001.png", value=255)

    captured: dict[str, object] = {}

    def fake_run_da3(command, input_dir, output_dir):
        captured["run_da3"] = (command, input_dir, output_dir)

    def fake_load_da3_prediction(output_dir):
        captured["load_da3_prediction"] = output_dir
        return {
            "depth": np.array([np.ones((4, 4), dtype=np.float32), np.ones((4, 4), dtype=np.float32)]),
            "conf": np.array([np.ones((4, 4), dtype=np.float32), np.ones((4, 4), dtype=np.float32)]),
            "intrinsics": np.array([np.eye(3, dtype=np.float32), np.eye(3, dtype=np.float32)]),
            "extrinsics": np.array([np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32)]),
        }

    def fake_fuse_prediction(prediction, masks, min_confidence):
        captured["fuse_prediction"] = (prediction, masks, min_confidence)
        return np.array([[1.0, 2.0, 3.0]], dtype=np.float32)

    def fake_write_fused_geometry(points, output_dir):
        captured["write_fused_geometry"] = (points, output_dir)
        return {"point_cloud_path": output_dir / "fused_cloud.ply", "mesh_path": output_dir / "fused_mesh.ply"}

    monkeypatch.setattr("turntable_scanner.cli.run_da3", fake_run_da3)
    monkeypatch.setattr("turntable_scanner.cli.load_da3_prediction", fake_load_da3_prediction)
    monkeypatch.setattr("turntable_scanner.cli.fuse_prediction", fake_fuse_prediction)
    monkeypatch.setattr("turntable_scanner.cli.write_fused_geometry", fake_write_fused_geometry)

    runner = CliRunner()
    result = runner.invoke(app, ["reconstruct", "scan-001", "--scans-root", str(tmp_path), "--min-confidence", "0.25"])

    assert result.exit_code == 0
    assert result.stdout.strip().endswith("fused_cloud.ply")
    assert captured["run_da3"][0][1:] == ("-m", "da3_worker")
    assert Path(captured["run_da3"][0][0]).name.startswith("python")
    assert captured["run_da3"][1] == scan_paths.segmented_dir / "masked"
    assert captured["run_da3"][2] == scan_paths.reconstruction_dir / "da3"
    prediction, masks, min_confidence = captured["fuse_prediction"]
    assert prediction["depth"].shape == (2, 4, 4)
    assert min_confidence == 0.25
    assert np.array_equal(masks[0], np.full((4, 4), 255, dtype=np.uint8))
    assert np.array_equal(masks[1], np.zeros((4, 4), dtype=np.uint8))


def test_reconstruct_command_rejects_missing_mask(monkeypatch, tmp_path) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    records = [
        {
            "frame_path": str(scan_paths.selected_views_dir / "selected" / "frame_0000.png"),
            "mask_path": str(scan_paths.segmented_dir / "masks" / "frame_0000.png"),
            "masked_path": str(scan_paths.segmented_dir / "masked" / "frame_0000.png"),
            "is_valid": True,
            "bbox": [0, 0, 3, 3],
        }
    ]
    _write_segmentation_manifest(scan_paths, records)

    monkeypatch.setattr("turntable_scanner.cli.run_da3", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "turntable_scanner.cli.load_da3_prediction",
        lambda _output_dir: {
            "depth": np.array([np.ones((4, 4), dtype=np.float32)]),
            "conf": np.array([np.ones((4, 4), dtype=np.float32)]),
            "intrinsics": np.array([np.eye(3, dtype=np.float32)]),
            "extrinsics": np.array([np.eye(4, dtype=np.float32)]),
        },
    )

    runner = CliRunner()
    result = runner.invoke(app, ["reconstruct", "scan-001", "--scans-root", str(tmp_path)])

    assert result.exit_code != 0
    assert "missing mask" in result.output.lower()
    assert "frame_0000.png" in result.output


def test_reconstruct_command_validates_manifest_before_running_da3(monkeypatch, tmp_path) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    scan_paths.segmented_dir.mkdir(parents=True, exist_ok=True)

    called = {"run_da3": 0}

    def fake_run_da3(*args, **kwargs):
        called["run_da3"] += 1

    monkeypatch.setattr("turntable_scanner.cli.run_da3", fake_run_da3)

    runner = CliRunner()
    result = runner.invoke(app, ["reconstruct", "scan-001", "--scans-root", str(tmp_path)])

    assert result.exit_code != 0
    assert "missing segmentation manifest" in result.output.lower()
    assert called["run_da3"] == 0


def test_reconstruct_command_rejects_invalid_segmentation_manifest_before_running_da3(
    monkeypatch, tmp_path
) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    scan_paths.segmented_dir.mkdir(parents=True, exist_ok=True)
    (scan_paths.segmented_dir / "segmentation_manifest.json").write_text("{", encoding="utf-8")

    called = {"run_da3": 0}

    def fake_run_da3(*args, **kwargs):
        called["run_da3"] += 1

    monkeypatch.setattr("turntable_scanner.cli.run_da3", fake_run_da3)

    runner = CliRunner()
    result = runner.invoke(app, ["reconstruct", "scan-001", "--scans-root", str(tmp_path)])

    assert result.exit_code != 0
    assert "invalid segmentation manifest" in result.output.lower()
    assert called["run_da3"] == 0


def test_generate_cad_command_runs_both_backends_and_executes_all_candidates(
    monkeypatch, tmp_path
) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    scan_paths.reconstruction_dir.mkdir(parents=True, exist_ok=True)
    (scan_paths.reconstruction_dir / "fused_cloud.ply").write_text("ply\n", encoding="utf-8")

    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    )

    captured: dict[str, object] = {"backends": [], "executed": []}

    def fake_read_point_cloud(path: str):
        captured["read_point_cloud"] = Path(path)
        return point_cloud

    def fake_prepare_backend_input(points, output_path, n_points=256):
        captured["prepare_backend_input"] = (points.copy(), output_path, n_points)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, np.asarray(points))
        return output_path

    def fake_run_backend(backend_name, command, input_points, output_dir):
        captured["backends"].append((backend_name, command, input_points, output_dir))
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "candidate_002.py").write_text("result = 2", encoding="utf-8")
        (output_dir / "candidate_001.py").write_text("result = 1", encoding="utf-8")
        return output_dir

    def fake_execute_candidate(script_path, output_dir):
        captured["executed"].append((script_path, output_dir))
        return SimpleNamespace(
            success=True,
            step_path=output_dir / f"{script_path.stem}.step",
            stl_path=output_dir / f"{script_path.stem}.stl",
        )

    monkeypatch.setattr("turntable_scanner.cli.o3d.io.read_point_cloud", fake_read_point_cloud)
    monkeypatch.setattr("turntable_scanner.cli.prepare_backend_input", fake_prepare_backend_input)
    monkeypatch.setattr("turntable_scanner.cli.run_backend", fake_run_backend)
    monkeypatch.setattr("turntable_scanner.cli.execute_candidate", fake_execute_candidate)

    runner = CliRunner()
    result = runner.invoke(app, ["generate-cad", "scan-001", "--scans-root", str(tmp_path)])

    assert result.exit_code == 0
    assert result.stdout.strip() == "4"
    assert captured["read_point_cloud"] == scan_paths.reconstruction_dir / "fused_cloud.ply"
    assert captured["prepare_backend_input"][1] == scan_paths.cad_dir / "normalized_points.npy"
    assert captured["prepare_backend_input"][2] == 256
    assert [item[0] for item in captured["backends"]] == ["cadrille", "cad_recode"]
    assert all(item[1] == scan_paths.cad_dir / "exports" for item in captured["executed"])
    assert len(captured["executed"]) == 4


def test_validate_command_emits_best_ranked_candidate(monkeypatch, tmp_path) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    scan_paths.reconstruction_dir.mkdir(parents=True, exist_ok=True)
    exports_dir = scan_paths.cad_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    (scan_paths.reconstruction_dir / "fused_cloud.ply").write_text("ply\n", encoding="utf-8")
    first_candidate = exports_dir / "first.stl"
    second_candidate = exports_dir / "second.stl"
    first_candidate.write_text("first", encoding="utf-8")
    second_candidate.write_text("second", encoding="utf-8")

    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
    )

    monkeypatch.setattr("turntable_scanner.cli.o3d.io.read_point_cloud", lambda _path: point_cloud)
    monkeypatch.setattr(
        "turntable_scanner.cli.rank_candidates",
        lambda reference_points, candidates: [
            {"stl_path": second_candidate},
            {"stl_path": first_candidate},
        ],
    )

    runner = CliRunner()
    result = runner.invoke(app, ["validate", "scan-001", "--scans-root", str(tmp_path)])

    assert result.exit_code == 0
    assert result.stdout.strip() == str(second_candidate)


def test_run_pipeline_command_emits_summary_path(monkeypatch, tmp_path) -> None:
    summary_path = tmp_path / "scan-001" / "validation" / "summary.json"

    def fake_run_vertical_slice(scan_id, settings):
        assert scan_id == "scan-001"
        assert settings.scans_root == tmp_path
        return summary_path

    monkeypatch.setattr("turntable_scanner.pipeline.run_vertical_slice", fake_run_vertical_slice)

    runner = CliRunner()
    result = runner.invoke(app, ["run-pipeline", "scan-001", "--scans-root", str(tmp_path)])

    assert result.exit_code == 0
    assert result.stdout.strip() == str(summary_path)


def test_reconstruct_command_rejects_unreadable_mask(monkeypatch, tmp_path) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    records = [
        {
            "frame_path": str(scan_paths.selected_views_dir / "selected" / "frame_0000.png"),
            "mask_path": str(scan_paths.segmented_dir / "masks" / "frame_0000.png"),
            "masked_path": str(scan_paths.segmented_dir / "masked" / "frame_0000.png"),
            "is_valid": True,
            "bbox": [0, 0, 3, 3],
        }
    ]
    _write_segmentation_manifest(scan_paths, records)
    mask_dir = scan_paths.segmented_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    (mask_dir / "frame_0000.png").write_text("not a png", encoding="utf-8")

    monkeypatch.setattr("turntable_scanner.cli.run_da3", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "turntable_scanner.cli.load_da3_prediction",
        lambda _output_dir: {
            "depth": np.array([np.ones((4, 4), dtype=np.float32)]),
            "conf": np.array([np.ones((4, 4), dtype=np.float32)]),
            "intrinsics": np.array([np.eye(3, dtype=np.float32)]),
            "extrinsics": np.array([np.eye(4, dtype=np.float32)]),
        },
    )

    runner = CliRunner()
    result = runner.invoke(app, ["reconstruct", "scan-001", "--scans-root", str(tmp_path)])

    assert result.exit_code != 0
    assert "could not read mask" in result.output.lower()
    assert "frame_0000.png" in result.output


def test_reconstruct_command_rejects_bad_da3_command_configuration(
    monkeypatch, tmp_path
) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    _write_segmentation_manifest(
        scan_paths,
        [
            {
                "frame_path": str(scan_paths.selected_views_dir / "selected" / "frame_0000.png"),
                "mask_path": str(scan_paths.segmented_dir / "masks" / "frame_0000.png"),
                "masked_path": str(scan_paths.segmented_dir / "masked" / "frame_0000.png"),
                "is_valid": True,
                "bbox": [0, 0, 3, 3],
            }
        ],
    )
    mask_dir = scan_paths.segmented_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    _write_mask(mask_dir / "frame_0000.png")
    masked_dir = scan_paths.segmented_dir / "masked"
    masked_dir.mkdir(parents=True, exist_ok=True)
    _write_mask(masked_dir / "frame_0000.png")
    monkeypatch.setenv("DA3_COMMAND", "   ")

    runner = CliRunner()
    result = runner.invoke(app, ["reconstruct", "scan-001", "--scans-root", str(tmp_path)])

    assert result.exit_code != 0
    assert "da3_command" in result.output.lower() or "da3_command" in result.stdout.lower()
    assert "must not be empty or whitespace" in result.output.lower()


def test_reconstruct_command_rejects_invalid_manifest_record(monkeypatch, tmp_path) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    _write_segmentation_manifest(
        scan_paths,
        [
            {
                "frame_path": str(scan_paths.selected_views_dir / "selected" / "frame_0000.png"),
                "mask_path": str(scan_paths.segmented_dir / "masks" / "frame_0000.png"),
                "masked_path": str(scan_paths.segmented_dir / "masked" / "frame_0000.png"),
                "bbox": [0, 0, 3, 3],
            }
        ],
    )

    monkeypatch.setattr("turntable_scanner.cli.run_da3", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "turntable_scanner.cli.load_da3_prediction",
        lambda _output_dir: {
            "depth": np.array([np.ones((4, 4), dtype=np.float32)]),
            "conf": np.array([np.ones((4, 4), dtype=np.float32)]),
            "intrinsics": np.array([np.eye(3, dtype=np.float32)]),
            "extrinsics": np.array([np.eye(4, dtype=np.float32)]),
        },
    )

    runner = CliRunner()
    result = runner.invoke(app, ["reconstruct", "scan-001", "--scans-root", str(tmp_path)])

    assert result.exit_code != 0
    assert "invalid frame record" in result.output.lower()
    assert "missing is_valid" in result.output.lower()


def test_reconstruct_command_rejects_frame_count_mismatch(monkeypatch, tmp_path) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    records = [
        {
            "frame_path": str(scan_paths.selected_views_dir / "selected" / "frame_0000.png"),
            "mask_path": str(scan_paths.segmented_dir / "masks" / "frame_0000.png"),
            "masked_path": str(scan_paths.segmented_dir / "masked" / "frame_0000.png"),
            "is_valid": True,
            "bbox": [0, 0, 3, 3],
        },
        {
            "frame_path": str(scan_paths.selected_views_dir / "selected" / "frame_0001.png"),
            "mask_path": str(scan_paths.segmented_dir / "masks" / "frame_0001.png"),
            "masked_path": str(scan_paths.segmented_dir / "masked" / "frame_0001.png"),
            "is_valid": True,
            "bbox": [0, 0, 3, 3],
        },
    ]
    _write_segmentation_manifest(scan_paths, records)
    mask_dir = scan_paths.segmented_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    _write_mask(mask_dir / "frame_0000.png")
    _write_mask(mask_dir / "frame_0001.png")

    monkeypatch.setattr("turntable_scanner.cli.run_da3", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "turntable_scanner.cli.load_da3_prediction",
        lambda _output_dir: {
            "depth": np.array([np.ones((4, 4), dtype=np.float32)]),
            "conf": np.array([np.ones((4, 4), dtype=np.float32)]),
            "intrinsics": np.array([np.eye(3, dtype=np.float32)]),
            "extrinsics": np.array([np.eye(4, dtype=np.float32)]),
        },
    )

    runner = CliRunner()
    result = runner.invoke(app, ["reconstruct", "scan-001", "--scans-root", str(tmp_path)])

    assert result.exit_code != 0
    assert "frame count" in result.output.lower()


def test_reconstruct_command_fails_when_fusion_yields_zero_points(monkeypatch, tmp_path) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    records = [
        {
            "frame_path": str(scan_paths.selected_views_dir / "selected" / "frame_0000.png"),
            "mask_path": str(scan_paths.segmented_dir / "masks" / "frame_0000.png"),
            "masked_path": str(scan_paths.segmented_dir / "masked" / "frame_0000.png"),
            "is_valid": True,
            "bbox": [0, 0, 3, 3],
        }
    ]
    _write_segmentation_manifest(scan_paths, records)
    mask_dir = scan_paths.segmented_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    _write_mask(mask_dir / "frame_0000.png")

    monkeypatch.setattr("turntable_scanner.cli.run_da3", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "turntable_scanner.cli.load_da3_prediction",
        lambda _output_dir: {
            "depth": np.array([np.ones((4, 4), dtype=np.float32)]),
            "conf": np.array([np.ones((4, 4), dtype=np.float32)]),
            "intrinsics": np.array([np.eye(3, dtype=np.float32)]),
            "extrinsics": np.array([np.eye(4, dtype=np.float32)]),
        },
    )
    monkeypatch.setattr(
        "turntable_scanner.cli.fuse_prediction",
        lambda **_kwargs: np.empty((0, 3), dtype=np.float32),
    )
    monkeypatch.setattr(
        "turntable_scanner.cli.write_fused_geometry",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not write")),
    )

    runner = CliRunner()
    result = runner.invoke(app, ["reconstruct", "scan-001", "--scans-root", str(tmp_path)])

    assert result.exit_code != 0
    assert "no fused points" in result.output.lower()
