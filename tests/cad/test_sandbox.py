from pathlib import Path

import pytest

from turntable_scanner.cad.sandbox import execute_candidate
from turntable_scanner.cad.sandbox_worker import export_candidate


def test_execute_candidate_exports_step_and_stl(tmp_path: Path) -> None:
    script_path = tmp_path / "cadrille" / "candidate_001.py"
    script_path.parent.mkdir(parents=True)
    script_path.write_text(
        "import cadquery as cq\nresult = cq.Workplane('XY').box(1, 2, 3)\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "output"

    result = execute_candidate(script_path, output_dir)

    assert result.success is True
    assert result.step_path == output_dir / "cadrille__candidate_001.step"
    assert result.stl_path == output_dir / "cadrille__candidate_001.stl"
    assert result.step_path.exists()
    assert result.stl_path.exists()


def test_execute_candidate_rejects_scripts_without_result(tmp_path: Path) -> None:
    script_path = tmp_path / "candidate_002.py"
    script_path.write_text("value = 1\n", encoding="utf-8")
    output_dir = tmp_path / "output"

    with pytest.raises(RuntimeError, match="result"):
        execute_candidate(script_path, output_dir)


def test_export_candidate_uses_backend_directory_in_output_names(monkeypatch, tmp_path: Path) -> None:
    class FakeCadQueryObject:
        def exportStep(self, file_name: str, **_kwargs) -> object:
            Path(file_name).write_text("step", encoding="utf-8")
            return object()

        def exportStl(self, file_name: str, **_kwargs) -> bool:
            Path(file_name).write_text("stl", encoding="utf-8")
            return True

    def fake_run_path(script: str) -> dict[str, object]:
        return {"result": FakeCadQueryObject()}

    monkeypatch.setattr("turntable_scanner.cad.sandbox_worker.runpy.run_path", fake_run_path)

    cadrille_script = tmp_path / "cadrille" / "candidate_001.py"
    cad_recode_script = tmp_path / "cad_recode" / "candidate_001.py"
    cadrille_script.parent.mkdir(parents=True)
    cad_recode_script.parent.mkdir(parents=True)
    cadrille_script.write_text("result = None\n", encoding="utf-8")
    cad_recode_script.write_text("result = None\n", encoding="utf-8")

    output_dir = tmp_path / "exports"
    first_step, first_stl = export_candidate(cadrille_script, output_dir)
    second_step, second_stl = export_candidate(cad_recode_script, output_dir)

    assert first_step.name == "cadrille__candidate_001.step"
    assert first_stl.name == "cadrille__candidate_001.stl"
    assert second_step.name == "cad_recode__candidate_001.step"
    assert second_stl.name == "cad_recode__candidate_001.stl"
    assert first_step != second_step
    assert first_stl != second_stl
