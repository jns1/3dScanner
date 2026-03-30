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
    depth = np.load(output_dir / "depth.npy")
    conf = np.load(output_dir / "conf.npy")
    intrinsics = np.load(output_dir / "intrinsics.npy")
    extrinsics = np.load(output_dir / "extrinsics.npy")

    if depth.ndim != 3:
        raise RuntimeError(f"Invalid DA3 depth array shape: expected (frames, height, width), got {depth.shape}")
    if conf.ndim != 3:
        raise RuntimeError(f"Invalid DA3 confidence array shape: expected (frames, height, width), got {conf.shape}")
    if depth.shape != conf.shape:
        raise RuntimeError(
            "Invalid DA3 prediction shapes: depth and confidence arrays must have matching frame counts and per-frame dimensions"
        )
    if intrinsics.ndim != 3 or intrinsics.shape[1:] != (3, 3):
        raise RuntimeError(
            f"Invalid DA3 intrinsics array shape: expected (frames, 3, 3), got {intrinsics.shape}"
        )
    if extrinsics.ndim != 3 or extrinsics.shape[1:] not in ((3, 4), (4, 4)):
        raise RuntimeError(
            f"Invalid DA3 extrinsics array shape: expected (frames, 3, 4) or (frames, 4, 4), got {extrinsics.shape}"
        )

    frame_count = depth.shape[0]
    if intrinsics.shape[0] != frame_count:
        raise RuntimeError(
            "Invalid DA3 prediction shapes: intrinsics frame count must match depth and confidence frame counts"
        )
    if extrinsics.shape[0] != frame_count:
        raise RuntimeError(
            "Invalid DA3 prediction shapes: extrinsics frame count must match depth and confidence frame counts"
        )

    return {
        "depth": depth,
        "conf": conf,
        "intrinsics": intrinsics,
        "extrinsics": extrinsics,
    }
