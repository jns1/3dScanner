from __future__ import annotations

import json

import cv2
import numpy as np

from turntable_scanner.artifacts import ScanPaths
from turntable_scanner.settings import ViewSelectionSettings
from turntable_scanner.views.scoring import blur_score, brightness_score, novelty_score


def select_candidate_frames(
    frames: list[np.ndarray],
    timestamps: list[float],
    settings: ViewSelectionSettings,
) -> list[dict[str, float | int | str]]:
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
                "source_index": source_index,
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
    timestamps = json.loads(manifest_path.read_text(encoding="utf-8"))["timestamps"]

    capture = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        if frame_index % settings.sample_stride == 0:
            frames.append(frame)
        frame_index += 1
    capture.release()

    sampled_timestamps = timestamps[:: settings.sample_stride]
    selected = select_candidate_frames(frames=frames, timestamps=sampled_timestamps, settings=settings)
    selected_dir = scan_paths.selected_views_dir / "selected"
    selected_dir.mkdir(parents=True, exist_ok=True)

    for kept_index, item in enumerate(selected):
        source_index = int(item["source_index"])
        output_path = selected_dir / f"frame_{kept_index:04d}.png"
        cv2.imwrite(str(output_path), frames[source_index])
        item["frame_path"] = str(output_path)

    (scan_paths.selected_views_dir / "selection_manifest.json").write_text(
        json.dumps(selected, indent=2),
        encoding="utf-8",
    )
    return selected
