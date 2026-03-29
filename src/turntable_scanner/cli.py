from __future__ import annotations

from pathlib import Path

import click
import typer

from turntable_scanner.artifacts import ScanPaths
from turntable_scanner.capture.webcam import record_scan
from turntable_scanner.segmentation.background import segment_selected_views
from turntable_scanner.settings import CaptureSettings, ViewSelectionSettings
from turntable_scanner.settings import SegmentationSettings
from turntable_scanner.views.selection import select_views_from_video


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
def select_views(
    scan_id: str,
    scans_root: Path = typer.Option(Path("runs")),
    sample_stride: int = typer.Option(3),
    max_frames: int = typer.Option(24),
    min_blur_score: float = typer.Option(30.0),
    min_novelty_score: float = typer.Option(0.08),
) -> None:
    scan_paths = ScanPaths.from_root(scans_root, scan_id)
    try:
        settings = ViewSelectionSettings(
            sample_stride=sample_stride,
            max_frames=max_frames,
            min_blur_score=min_blur_score,
            min_novelty_score=min_novelty_score,
        )
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc
    selected = select_views_from_video(scan_paths=scan_paths, settings=settings)
    typer.echo(len(selected))


@app.command("segment")
def segment(
    scan_id: str,
    scans_root: Path = typer.Option(Path("runs")),
    difference_threshold: int = typer.Option(25),
    min_mask_area_ratio: float = typer.Option(0.01),
    crop_padding_px: int = typer.Option(16),
) -> None:
    scan_paths = ScanPaths.from_root(scans_root, scan_id)
    settings = SegmentationSettings(
        difference_threshold=difference_threshold,
        min_mask_area_ratio=min_mask_area_ratio,
        crop_padding_px=crop_padding_px,
    )
    records = segment_selected_views(scan_paths=scan_paths, settings=settings)
    typer.echo(sum(1 for item in records if item["is_valid"]))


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
