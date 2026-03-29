from pathlib import Path

import numpy as np

from turntable_scanner.artifacts import ScanPaths
from turntable_scanner.capture.webcam import record_scan
from turntable_scanner.settings import CaptureSettings


class FakeCapture:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = iter(frames)

    def isOpened(self) -> bool:
        return True

    def set(self, *_args) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        try:
            return True, next(self._frames)
        except StopIteration:
            return False, None

    def release(self) -> None:
        return None


class FakeWriter:
    def __init__(self, path: Path, _fps: float, _size: tuple[int, int]) -> None:
        self.path = path
        self.frames: list[np.ndarray] = []
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch()

    def write(self, frame: np.ndarray) -> None:
        self.frames.append(frame.copy())

    def release(self) -> None:
        return None


def test_record_scan_writes_video_and_manifest(tmp_path: Path) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    scan_paths.ensure()
    settings = CaptureSettings(
        duration_seconds=0.2,
        fps=5.0,
        frame_width=8,
        frame_height=6,
    )
    frames = [np.full((6, 8, 3), fill_value=index, dtype=np.uint8) for index in range(4)]
    ticks = iter([0.0, 0.0, 0.05, 0.10, 0.15, 0.21])

    manifest = record_scan(
        scan_paths=scan_paths,
        settings=settings,
        capture_factory=lambda _index: FakeCapture(frames),
        writer_factory=lambda path, fps, size: FakeWriter(path, fps, size),
        monotonic=lambda: next(ticks),
    )

    assert manifest["frame_count"] == 4
    assert Path(manifest["video_path"]).exists()
    assert (scan_paths.capture_dir / "capture_manifest.json").exists()
