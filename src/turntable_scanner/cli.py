from __future__ import annotations

from pathlib import Path

import typer

from turntable_scanner.artifacts import ScanPaths
from turntable_scanner.capture.webcam import record_scan
from turntable_scanner.settings import CaptureSettings


app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command("capture")
def capture(
    scan_id: str,
    scans_root: Path = typer.Option(Path("runs")),
    duration_seconds: float = typer.Option(12.0),
    camera_index: int = typer.Option(0),
    fps: float = typer.Option(30.0),
    frame_width: int = typer.Option(1280),
    frame_height: int = typer.Option(720),
) -> None:
    scan_paths = ScanPaths.from_root(scans_root, scan_id)
    settings = CaptureSettings(
        duration_seconds=duration_seconds,
        camera_index=camera_index,
        fps=fps,
        frame_width=frame_width,
        frame_height=frame_height,
    )
    manifest = record_scan(scan_paths=scan_paths, settings=settings)
    typer.echo(manifest["video_path"])


@app.command("select-views")
def select_views() -> None:
    typer.echo("select-views not implemented")


@app.command("segment")
def segment() -> None:
    typer.echo("segment not implemented")


@app.command("reconstruct")
def reconstruct() -> None:
    typer.echo("reconstruct not implemented")


@app.command("generate-cad")
def generate_cad() -> None:
    typer.echo("generate-cad not implemented")


@app.command("validate")
def validate() -> None:
    typer.echo("validate not implemented")


@app.command("run-pipeline")
def run_pipeline() -> None:
    typer.echo("run-pipeline not implemented")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
