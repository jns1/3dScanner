from pathlib import Path

from turntable_scanner.artifacts import ScanPaths


def test_scan_paths_creates_expected_directories(tmp_path: Path) -> None:
    paths = ScanPaths.from_root(tmp_path, "scan-001")
    paths.ensure()

    assert paths.scan_dir == tmp_path / "scan-001"
    assert paths.capture_dir.exists()
    assert paths.selected_views_dir.exists()
    assert paths.segmented_dir.exists()
    assert paths.reconstruction_dir.exists()
    assert paths.cad_dir.exists()
    assert paths.validation_dir.exists()
