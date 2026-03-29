from typer.testing import CliRunner

from turntable_scanner.cli import app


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
