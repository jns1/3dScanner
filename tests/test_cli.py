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
