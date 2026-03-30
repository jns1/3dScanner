from __future__ import annotations

from pathlib import Path
import subprocess


def run_backend(
    backend_name: str,
    command: tuple[str, ...],
    input_points: Path,
    output_dir: Path,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [*command, "--input-points", str(input_points), "--output-dir", str(output_dir)]
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"{backend_name} backend failed with exit code {exc.returncode}") from exc
    return output_dir


def collect_candidates(output_dir: Path) -> list[Path]:
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return []
    return sorted(path for path in output_dir.glob("candidate_*.py") if path.is_file())
