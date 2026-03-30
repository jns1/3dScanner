from __future__ import annotations

from pathlib import Path
import subprocess

import numpy as np


REQUIRED_DA3_OUTPUTS = ("depth.npy", "conf.npy", "intrinsics.npy", "extrinsics.npy")


def run_da3(command: tuple[str, ...], input_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [*command, "--input-dir", str(input_dir), "--output-dir", str(output_dir)]
    subprocess.run(cmd, check=True)


def load_da3_prediction(output_dir: Path) -> dict[str, np.ndarray]:
    missing = [name for name in REQUIRED_DA3_OUTPUTS if not (output_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing DA3 output files: {missing}")
    return {
        "depth": np.load(output_dir / "depth.npy"),
        "conf": np.load(output_dir / "conf.npy"),
        "intrinsics": np.load(output_dir / "intrinsics.npy"),
        "extrinsics": np.load(output_dir / "extrinsics.npy"),
    }
