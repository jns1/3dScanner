from __future__ import annotations

import argparse
from pathlib import Path
import runpy
import sys

from turntable_scanner.cad.sandbox import candidate_export_stem


def _resolve_cadquery_object(script_globals: dict[str, object]) -> object:
    if "result" not in script_globals:
        raise RuntimeError("candidate script must assign a CadQuery object to result")
    result = script_globals["result"]
    if result is None:
        raise RuntimeError("candidate script assigned None to result")
    return result


def _shape_from_result(result: object) -> object:
    if hasattr(result, "val") and callable(getattr(result, "val")):
        result = result.val()
    if not hasattr(result, "exportStep") or not hasattr(result, "exportStl"):
        raise RuntimeError("candidate result must expose CadQuery export methods")
    return result


def export_candidate(script_path: Path, output_dir: Path) -> tuple[Path, Path]:
    sys.path.insert(0, str(script_path.parent))
    script_globals = runpy.run_path(str(script_path))
    cadquery_object = _shape_from_result(_resolve_cadquery_object(script_globals))
    output_dir.mkdir(parents=True, exist_ok=True)
    export_stem = candidate_export_stem(script_path)
    step_path = output_dir / f"{export_stem}.step"
    stl_path = output_dir / f"{export_stem}.stl"

    cadquery_object.exportStep(str(step_path))
    if not step_path.exists():
        raise RuntimeError(f"candidate export did not create STEP file at {step_path}")
    stl_written = cadquery_object.exportStl(str(stl_path))
    if not stl_written or not stl_path.exists():
        raise RuntimeError(f"candidate export did not create STL file at {stl_path}")
    return step_path, stl_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute a candidate CadQuery script in isolation")
    parser.add_argument("--script-path", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    export_candidate(args.script_path, args.output_dir)


if __name__ == "__main__":
    main()
