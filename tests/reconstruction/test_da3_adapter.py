from pathlib import Path
import subprocess

import numpy as np
import pytest

from turntable_scanner.reconstruction.da3_adapter import load_da3_prediction, run_da3


def test_run_da3_appends_required_flags(monkeypatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    def fake_run(cmd: list[str], check: bool) -> None:
        captured["cmd"] = cmd
        captured["check"] = check

    monkeypatch.setattr(subprocess, "run", fake_run)
    input_dir = tmp_path / "masked"
    output_dir = tmp_path / "da3"
    input_dir.mkdir()

    run_da3(("python", "-m", "da3_worker"), input_dir=input_dir, output_dir=output_dir)

    assert captured["cmd"] == [
        "python",
        "-m",
        "da3_worker",
        "--input-dir",
        str(input_dir),
        "--output-dir",
        str(output_dir),
    ]
    assert captured["check"] is True


def test_load_da3_prediction_requires_all_output_arrays(tmp_path: Path) -> None:
    output_dir = tmp_path / "da3"
    output_dir.mkdir()
    depth = np.zeros((1, 2, 2), dtype=np.float32)
    conf = np.ones((1, 2, 2), dtype=np.float32)
    intrinsics = np.repeat(np.eye(3, dtype=np.float32)[None, ...], 1, axis=0)
    extrinsics = np.repeat(np.eye(4, dtype=np.float32)[None, ...], 1, axis=0)
    np.save(output_dir / "depth.npy", depth)
    np.save(output_dir / "conf.npy", conf)
    np.save(output_dir / "intrinsics.npy", intrinsics)
    np.save(output_dir / "extrinsics.npy", extrinsics)

    prediction = load_da3_prediction(output_dir)

    assert np.array_equal(prediction["depth"], depth)
    assert np.array_equal(prediction["conf"], conf)
    assert np.array_equal(prediction["intrinsics"], intrinsics)
    assert np.array_equal(prediction["extrinsics"], extrinsics)


def test_load_da3_prediction_rejects_misaligned_array_shapes(tmp_path: Path) -> None:
    output_dir = tmp_path / "da3"
    output_dir.mkdir()
    np.save(output_dir / "depth.npy", np.zeros((2, 4, 4), dtype=np.float32))
    np.save(output_dir / "conf.npy", np.ones((1, 4, 4), dtype=np.float32))
    np.save(output_dir / "intrinsics.npy", np.repeat(np.eye(3, dtype=np.float32)[None, ...], 2, axis=0))
    np.save(output_dir / "extrinsics.npy", np.repeat(np.eye(4, dtype=np.float32)[None, ...], 2, axis=0))

    with pytest.raises(RuntimeError, match="matching frame counts|shape"):
        load_da3_prediction(output_dir)
