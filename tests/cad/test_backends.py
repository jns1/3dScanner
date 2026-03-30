from pathlib import Path
import subprocess

import numpy as np

from turntable_scanner.cad.backends import collect_candidates, run_backend


def test_run_backend_appends_required_flags_and_returns_output_dir(monkeypatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    def fake_run(cmd: list[str], check: bool) -> None:
        captured["cmd"] = cmd
        captured["check"] = check

    monkeypatch.setattr(subprocess, "run", fake_run)
    input_points = tmp_path / "input_points.npy"
    np.save(input_points, np.zeros((1, 3), dtype=np.float32))
    output_dir = tmp_path / "cadrille"

    result = run_backend("cadrille", ("python", "-m", "cadrille_worker"), input_points, output_dir)

    assert result == output_dir
    assert captured["cmd"] == [
        "python",
        "-m",
        "cadrille_worker",
        "--input-points",
        str(input_points),
        "--output-dir",
        str(output_dir),
    ]
    assert captured["check"] is True


def test_collect_candidates_returns_sorted_candidate_paths(tmp_path: Path) -> None:
    output_dir = tmp_path / "backend"
    output_dir.mkdir()
    (output_dir / "candidate_b.py").write_text("b = 1", encoding="utf-8")
    (output_dir / "candidate_a.py").write_text("a = 1", encoding="utf-8")
    (output_dir / "ignore.txt").write_text("ignore", encoding="utf-8")

    candidates = collect_candidates(output_dir)

    assert [path.name for path in candidates] == ["candidate_a.py", "candidate_b.py"]
