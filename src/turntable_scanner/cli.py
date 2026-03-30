from __future__ import annotations

import json
from pathlib import Path

import click
import cv2
import numpy as np
import open3d as o3d
import typer

from turntable_scanner.artifacts import ScanPaths
from turntable_scanner.cad import collect_candidates, execute_candidate, prepare_backend_input, run_backend
from turntable_scanner.capture.webcam import record_scan
from turntable_scanner.reconstruction.da3_adapter import load_da3_prediction, run_da3
from turntable_scanner.reconstruction.fusion import fuse_prediction, write_fused_geometry
from turntable_scanner.segmentation.background import segment_selected_views
from turntable_scanner.settings import (
    CaptureSettings,
    ConfigurationError,
    PipelineSettings,
    SegmentationSettings,
    ToolchainSettings,
    ViewSelectionSettings,
)
from turntable_scanner.validation.ranking import rank_candidates
from turntable_scanner.views.selection import select_views_from_video


app = typer.Typer(no_args_is_help=True, add_completion=False)


def _load_segmentation_records(manifest_path: Path) -> list[dict[str, object]]:
    try:
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RuntimeError(f"missing segmentation manifest at {manifest_path}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid segmentation manifest at {manifest_path}: {exc.msg}") from exc

    if not isinstance(raw_manifest, list):
        raise RuntimeError(
            f"invalid segmentation manifest at {manifest_path}: expected a list of frame records"
        )

    records: list[dict[str, object]] = []
    for index, record in enumerate(raw_manifest):
        if not isinstance(record, dict):
            raise RuntimeError(f"invalid frame record at index {index}: expected an object")
        for field in ("frame_path", "mask_path", "is_valid"):
            if field not in record:
                raise RuntimeError(f"invalid frame record at index {index}: missing {field}")
        if not isinstance(record["frame_path"], str) or not record["frame_path"].strip():
            raise RuntimeError(f"invalid frame record at index {index}: frame_path must be a non-empty string")
        if not isinstance(record["mask_path"], str) or not record["mask_path"].strip():
            raise RuntimeError(f"invalid frame record at index {index}: mask_path must be a non-empty string")
        if not isinstance(record["is_valid"], bool):
            raise RuntimeError(f"invalid frame record at index {index}: is_valid must be a boolean")
        records.append(record)
    return records


def _load_reconstruction_masks(records: list[dict[str, object]]) -> list[np.ndarray]:
    masks: list[np.ndarray] = []
    for index, record in enumerate(records):
        mask_path = Path(record["mask_path"])
        if not mask_path.exists():
            raise RuntimeError(f"missing mask at {mask_path}")
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"could not read mask at {mask_path}")
        if record["is_valid"]:
            masks.append(mask)
        else:
            masks.append(np.zeros_like(mask))
    return masks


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
def reconstruct(
    scan_id: str,
    scans_root: Path = typer.Option(Path("runs")),
    min_confidence: float = typer.Option(0.1),
) -> None:
    try:
        scan_paths = ScanPaths.from_root(scans_root, scan_id)
        manifest_path = scan_paths.segmented_dir / "segmentation_manifest.json"
        records = _load_segmentation_records(manifest_path)
        masks = _load_reconstruction_masks(records)
        toolchain = ToolchainSettings()
        da3_output_dir = scan_paths.reconstruction_dir / "da3"
        run_da3(
            command=toolchain.da3_command,
            input_dir=scan_paths.segmented_dir / "masked",
            output_dir=da3_output_dir,
        )
        prediction = load_da3_prediction(da3_output_dir)
        if prediction["depth"].shape[0] != len(records):
            raise RuntimeError(
                "DA3 prediction frame count does not match segmentation manifest records"
            )
        points = fuse_prediction(prediction=prediction, masks=masks, min_confidence=min_confidence)
        if len(points) == 0:
            raise RuntimeError("reconstruction produced no fused points")
        result = write_fused_geometry(points=points, output_dir=scan_paths.reconstruction_dir)
        typer.echo(result["point_cloud_path"])
    except (ConfigurationError, FileNotFoundError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc


@app.command("generate-cad")
def generate_cad(
    scan_id: str,
    scans_root: Path = typer.Option(Path("runs")),
) -> None:
    try:
        scan_paths = ScanPaths.from_root(scans_root, scan_id)
        fused_cloud_path = scan_paths.reconstruction_dir / "fused_cloud.ply"
        if not fused_cloud_path.exists():
            raise FileNotFoundError(f"missing fused point cloud at {fused_cloud_path}")

        fused_cloud = o3d.io.read_point_cloud(str(fused_cloud_path))
        points = np.asarray(fused_cloud.points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3:
            raise RuntimeError(
                f"invalid fused point cloud at {fused_cloud_path}: expected points with shape (n, 3)"
            )
        if len(points) == 0:
            raise RuntimeError(f"fused point cloud at {fused_cloud_path} contains no points")

        toolchain = ToolchainSettings()
        input_points_path = prepare_backend_input(points, scan_paths.cad_dir / "normalized_points.npy")
        exports_dir = scan_paths.cad_dir / "exports"
        backend_outputs = [
            run_backend("cadrille", toolchain.cadrille_command, input_points_path, scan_paths.cad_dir / "cadrille"),
            run_backend(
                "cad_recode",
                toolchain.cad_recode_command,
                input_points_path,
                scan_paths.cad_dir / "cad_recode",
            ),
        ]

        total_candidates = 0
        for backend_output_dir in backend_outputs:
            for candidate_path in collect_candidates(backend_output_dir):
                result = execute_candidate(candidate_path, exports_dir)
                if result.success:
                    total_candidates += 1
        typer.echo(total_candidates)
    except (ConfigurationError, FileNotFoundError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


@app.command("validate")
def validate(
    scan_id: str,
    scans_root: Path = typer.Option(Path("runs")),
) -> None:
    try:
        scan_paths = ScanPaths.from_root(scans_root, scan_id)
        fused_cloud_path = scan_paths.reconstruction_dir / "fused_cloud.ply"
        if not fused_cloud_path.exists():
            raise FileNotFoundError(f"missing fused point cloud at {fused_cloud_path}")

        point_cloud = o3d.io.read_point_cloud(str(fused_cloud_path))
        reference_points = np.asarray(point_cloud.points, dtype=np.float32)
        candidates = [
            {"backend": "unknown", "candidate_path": path, "stl_path": path}
            for path in sorted((scan_paths.cad_dir / "exports").glob("*.stl"))
        ]
        ranked = rank_candidates(reference_points=reference_points, candidates=candidates)
        typer.echo(ranked[0]["stl_path"] if ranked else "no candidates")
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


@app.command("run-pipeline")
def run_pipeline(
    scan_id: str,
    scans_root: Path = typer.Option(Path("runs")),
) -> None:
    from turntable_scanner.pipeline import run_vertical_slice

    try:
        summary_path = run_vertical_slice(
            scan_id=scan_id,
            settings=PipelineSettings(scans_root=scans_root),
        )
        typer.echo(summary_path)
    except (ConfigurationError, FileNotFoundError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


def main() -> None:
    app()


if __name__ == "__main__":
    main()
