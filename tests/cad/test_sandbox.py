from pathlib import Path

import pytest

from turntable_scanner.cad.sandbox import execute_candidate


def test_execute_candidate_exports_step_and_stl(tmp_path: Path) -> None:
    script_path = tmp_path / "candidate_001.py"
    script_path.write_text(
        "import cadquery as cq\nresult = cq.Workplane('XY').box(1, 2, 3)\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "output"

    result = execute_candidate(script_path, output_dir)

    assert result.success is True
    assert result.step_path == output_dir / "candidate_001.step"
    assert result.stl_path == output_dir / "candidate_001.stl"
    assert result.step_path.exists()
    assert result.stl_path.exists()


def test_execute_candidate_rejects_scripts_without_result(tmp_path: Path) -> None:
    script_path = tmp_path / "candidate_002.py"
    script_path.write_text("value = 1\n", encoding="utf-8")
    output_dir = tmp_path / "output"

    with pytest.raises(RuntimeError, match="result"):
        execute_candidate(script_path, output_dir)
