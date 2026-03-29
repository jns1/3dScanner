from __future__ import annotations

import json
import shutil

import cv2
import numpy as np

from turntable_scanner.artifacts import ScanPaths
from turntable_scanner.settings import ViewSelectionSettings
from turntable_scanner.views.scoring import blur_score, brightness_score, novelty_score


def select_candidate_frames(
    frames: list[np.ndarray],
    timestamps: list[float],
    settings: ViewSelectionSettings,
    capture_indices: list[int] | None = None,
) -> list[dict[str, float | int | str]]:
    if capture_indices is None:
        capture_indices = list(range(len(frames)))
    if len(capture_indices) != len(frames):
        raise ValueError("capture_indices must match frames")

    selected: list[dict[str, float | int | str]] = []
    previous_selected: np.ndarray | None = None

    for source_index, frame in enumerate(frames):
        frame_blur = blur_score(frame)
        frame_brightness = brightness_score(
            frame,
            min_brightness=settings.min_brightness,
            max_brightness=settings.max_brightness,
        )
        frame_novelty = novelty_score(frame, previous_selected)

        if frame_blur < settings.min_blur_score:
            continue
        if frame_brightness == 0.0:
            continue
        if frame_novelty < settings.min_novelty_score and previous_selected is not None:
            continue

        selected.append(
            {
                "sample_index": source_index,
                "capture_index": capture_indices[source_index],
                "timestamp": timestamps[source_index],
                "blur_score": frame_blur,
                "novelty_score": frame_novelty,
            }
        )
        previous_selected = frame
        if len(selected) >= settings.max_frames:
            break

    return selected


def select_views_from_video(
    scan_paths: ScanPaths,
    settings: ViewSelectionSettings,
) -> list[dict[str, float | int | str]]:
    scan_paths.ensure()
    video_path = scan_paths.capture_dir / "raw.mp4"
    manifest_path = scan_paths.capture_dir / "capture_manifest.json"
    selected_dir = scan_paths.selected_views_dir / "selected"
    staging_dir = scan_paths.selected_views_dir / "selected.staging"
    staged_manifest_path = scan_paths.selected_views_dir / "selection_manifest.json.staging"
    selection_manifest_path = scan_paths.selected_views_dir / "selection_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    timestamps = manifest["timestamps"]
    expected_frame_count = int(manifest["frame_count"])

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"could not open raw video at {video_path}")

    frames: list[np.ndarray] = []
    sampled_capture_indices: list[int] = []
    sampled_timestamps: list[float] = []

    try:
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                if 0 < frame_index < expected_frame_count:
                    raise RuntimeError(f"video capture failed after {frame_index} frames from {video_path}")
                break
            if frame_index < len(timestamps) and frame_index % settings.sample_stride == 0:
                frames.append(frame)
                sampled_capture_indices.append(frame_index)
                sampled_timestamps.append(timestamps[frame_index])
            frame_index += 1
    finally:
        capture.release()

    if not frames:
        raise RuntimeError(f"no frames could be decoded from {video_path}")

    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    if staged_manifest_path.exists():
        staged_manifest_path.unlink()
    staging_dir.mkdir(parents=True, exist_ok=True)

    selected = select_candidate_frames(
        frames=frames,
        timestamps=sampled_timestamps,
        settings=settings,
        capture_indices=sampled_capture_indices,
    )

    try:
        for kept_index, item in enumerate(selected):
            output_path = selected_dir / f"frame_{kept_index:04d}.png"
            staging_output_path = staging_dir / f"frame_{kept_index:04d}.png"
            sample_index = int(item["sample_index"])
            if not cv2.imwrite(str(staging_output_path), frames[sample_index]):
                raise RuntimeError(f"could not write selected frame to {output_path}")
            item["frame_path"] = str(output_path)

        staged_manifest_path.write_text(
            json.dumps(selected, indent=2),
            encoding="utf-8",
        )
        backup_dir = scan_paths.selected_views_dir / "selected.previous"
        had_previous_selected = False
        if selected_dir.exists():
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            selected_dir.replace(backup_dir)
            had_previous_selected = True
        try:
            staging_dir.replace(selected_dir)
            staged_manifest_path.replace(selection_manifest_path)
        except Exception:
            if selected_dir.exists():
                shutil.rmtree(selected_dir)
            if had_previous_selected and backup_dir.exists():
                backup_dir.replace(selected_dir)
            raise
        else:
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        if staged_manifest_path.exists():
            staged_manifest_path.unlink()
        raise
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        if staged_manifest_path.exists():
            staged_manifest_path.unlink()

    return selected
