from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys


@dataclass(slots=True)
class CandidateExecutionResult:
    success: bool
    step_path: Path
    stl_path: Path


def execute_candidate(script_path: Path, output_dir: Path) -> CandidateExecutionResult:
    script_path = Path(script_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "turntable_scanner.cad.sandbox_worker",
        "--script-path",
        str(script_path),
        "--output-dir",
        str(output_dir),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        details = (exc.stderr or exc.stdout or "").strip()
        message = f"candidate execution failed for {script_path}"
        if details:
            message = f"{message}: {details}"
        raise RuntimeError(message) from exc

    step_path = output_dir / f"{script_path.stem}.step"
    stl_path = output_dir / f"{script_path.stem}.stl"
    if not step_path.exists():
        raise RuntimeError(f"candidate execution did not create STEP output at {step_path}")
    if not stl_path.exists():
        raise RuntimeError(f"candidate execution did not create STL output at {stl_path}")
    return CandidateExecutionResult(success=True, step_path=step_path, stl_path=stl_path)
