import json
from pathlib import Path

from turntable_scanner.artifacts import ScanPaths
from turntable_scanner.pipeline import write_failure_summary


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
