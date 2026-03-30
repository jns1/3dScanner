from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from turntable_scanner.artifacts import ScanPaths
from turntable_scanner.cad import collect_candidates, execute_candidate, prepare_backend_input, run_backend
from turntable_scanner.capture.webcam import record_scan
from turntable_scanner.reconstruction.da3_adapter import load_da3_prediction, run_da3
from turntable_scanner.reconstruction.fusion import fuse_prediction, write_fused_geometry
from turntable_scanner.segmentation.background import segment_selected_views
from turntable_scanner.settings import PipelineSettings
from turntable_scanner.validation.ranking import rank_candidates
from turntable_scanner.views.selection import select_views_from_video


def load_reconstruction_masks(records: list[dict[str, object]]) -> list[np.ndarray]:
    masks: list[np.ndarray] = []
    for record in records:
        mask_path = Path(str(record["mask_path"]))
        if not mask_path.exists():
            raise RuntimeError(f"missing mask at {mask_path}")
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"could not read mask at {mask_path}")
        if bool(record["is_valid"]):
            masks.append(mask)
        else:
            masks.append(np.zeros_like(mask))
    return masks


def write_failure_summary(scan_paths: ScanPaths, reason: str, mesh_path: Path) -> Path:
    summary_path = scan_paths.validation_dir / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "mesh_only",
        "reason": reason,
        "mesh_path": str(mesh_path),
    }
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return summary_path


def run_vertical_slice(scan_id: str, settings: PipelineSettings) -> Path:
    scan_paths = ScanPaths.from_root(settings.scans_root, scan_id)
    scan_paths.ensure()

    record_scan(scan_paths=scan_paths, settings=settings.capture)
    select_views_from_video(scan_paths=scan_paths, settings=settings.views)
    segmentation_records = segment_selected_views(scan_paths=scan_paths, settings=settings.segmentation)

    da3_output_dir = scan_paths.reconstruction_dir / "da3"
    run_da3(
        command=settings.toolchain.da3_command,
        input_dir=scan_paths.segmented_dir / "masked",
        output_dir=da3_output_dir,
    )
    prediction = load_da3_prediction(da3_output_dir)
    if prediction["depth"].shape[0] != len(segmentation_records):
        raise RuntimeError("DA3 prediction frame count does not match segmentation records")
    masks = load_reconstruction_masks(segmentation_records)
    points = fuse_prediction(prediction=prediction, masks=masks)
    if len(points) == 0:
        raise RuntimeError("reconstruction produced no fused points")
    geometry_paths = write_fused_geometry(points=points, output_dir=scan_paths.reconstruction_dir)

    backend_input = prepare_backend_input(points, scan_paths.cad_dir / "normalized_points.npy")
    generated_candidates: list[dict[str, object]] = []
    exports_dir = scan_paths.cad_dir / "exports"
    for backend_name, command in (
        ("cadrille", settings.toolchain.cadrille_command),
        ("cad_recode", settings.toolchain.cad_recode_command),
    ):
        try:
            backend_dir = run_backend(
                backend_name,
                command,
                backend_input,
                scan_paths.cad_dir / backend_name,
            )
        except Exception:
            continue
        for candidate_path in collect_candidates(backend_dir):
            try:
                execution = execute_candidate(candidate_path, exports_dir)
            except Exception:
                continue
            generated_candidates.append(
                {
                    "backend": backend_name,
                    "candidate_path": candidate_path,
                    "step_path": execution.step_path,
                    "stl_path": execution.stl_path,
                }
            )

    if not generated_candidates:
        return write_failure_summary(
            scan_paths=scan_paths,
            reason="both backends failed validation",
            mesh_path=geometry_paths["mesh_path"],
        )

    try:
        ranked = rank_candidates(reference_points=points, candidates=generated_candidates)
    except Exception:
        return write_failure_summary(
            scan_paths=scan_paths,
            reason="both backends failed validation",
            mesh_path=geometry_paths["mesh_path"],
        )

    if not ranked:
        return write_failure_summary(
            scan_paths=scan_paths,
            reason="both backends failed validation",
            mesh_path=geometry_paths["mesh_path"],
        )

    summary_path = scan_paths.validation_dir / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "cad_selected",
        "best_backend": ranked[0]["backend"],
        "best_candidate": str(ranked[0]["candidate_path"]),
        "step_path": str(ranked[0]["step_path"]),
        "stl_path": str(ranked[0]["stl_path"]),
        "chamfer_distance": float(ranked[0]["chamfer_distance"]),
    }
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return summary_path
