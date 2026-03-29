from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Protocol

import cv2
import numpy as np

from turntable_scanner.artifacts import ScanPaths
from turntable_scanner.settings import CaptureSettings


class CaptureDevice(Protocol):
    def isOpened(self) -> bool: ...

    def set(self, prop_id: int, value: float) -> bool: ...

    def read(self) -> tuple[bool, np.ndarray | None]: ...

    def release(self) -> None: ...


class VideoWriter(Protocol):
    def isOpened(self) -> bool: ...

    def write(self, frame: np.ndarray) -> None: ...

    def release(self) -> None: ...


def _default_capture_factory(camera_index: int) -> CaptureDevice:
    return cv2.VideoCapture(camera_index)


def _default_writer_factory(path: Path, fps: float, size: tuple[int, int]) -> VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(path), fourcc, fps, size)


def _frame_size(frame: np.ndarray) -> tuple[int, int]:
    if frame.ndim < 2:
        raise RuntimeError("capture returned a frame without spatial dimensions")
    height, width = frame.shape[:2]
    return width, height


def record_scan(
    scan_paths: ScanPaths,
    settings: CaptureSettings,
    capture_factory: Callable[[int], CaptureDevice] = _default_capture_factory,
    writer_factory: Callable[[Path, float, tuple[int, int]], VideoWriter] = _default_writer_factory,
    monotonic: Callable[[], float] = time.monotonic,
) -> dict[str, object]:
    scan_paths.ensure()
    video_path = scan_paths.capture_dir / "raw.mp4"
    manifest_path = scan_paths.capture_dir / "capture_manifest.json"

    capture = capture_factory(settings.camera_index)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera index {settings.camera_index}")

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, settings.frame_width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.frame_height)
    capture.set(cv2.CAP_PROP_FPS, settings.fps)

    start_time = monotonic()
    frame_count = 0
    timestamps: list[float] = []
    writer: VideoWriter | None = None

    try:
        ok, frame = capture.read()
        if not ok or frame is None:
            raise RuntimeError("capture produced no frames")

        actual_size = _frame_size(frame)
        writer = writer_factory(video_path, settings.fps, actual_size)
        if not writer.isOpened():
            raise RuntimeError(f"video writer could not be opened for {video_path}")

        while True:
            if _frame_size(frame) != actual_size:
                raise RuntimeError("capture returned a frame with unexpected dimensions")
            writer.write(frame)
            frame_count += 1
            elapsed = round(monotonic() - start_time, 6)
            timestamps.append(elapsed)
            if elapsed >= settings.duration_seconds:
                break

            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError(f"camera read failed after {frame_count} frames")
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    manifest = {
        "scan_id": scan_paths.scan_id,
        "video_path": str(video_path),
        "frame_count": frame_count,
        "fps": settings.fps,
        "frame_width": actual_size[0],
        "frame_height": actual_size[1],
        "timestamps": timestamps,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
