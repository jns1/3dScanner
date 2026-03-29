from pathlib import Path

import numpy as np
import pytest

from turntable_scanner.artifacts import ScanPaths
from turntable_scanner.capture.webcam import record_scan
from turntable_scanner.settings import CaptureSettings


class FakeCapture:
    def __init__(self, frames: list[np.ndarray], fail_after_reads: int | None = None) -> None:
        self._frames = iter(frames)
        self.fail_after_reads = fail_after_reads
        self.read_count = 0
        self.released = False

    def isOpened(self) -> bool:
        return True

    def set(self, *_args) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        self.read_count += 1
        if self.fail_after_reads is not None and self.read_count > self.fail_after_reads:
            return False, None
        try:
            return True, next(self._frames)
        except StopIteration:
            return False, None

    def release(self) -> None:
        self.released = True


class FakeWriter:
    def __init__(self, path: Path, _fps: float, _size: tuple[int, int]) -> None:
        self.path = path
        self.frames: list[np.ndarray] = []
        self.released = False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch()

    def isOpened(self) -> bool:
        return True

    def write(self, frame: np.ndarray) -> None:
        self.frames.append(frame.copy())

    def release(self) -> None:
        self.released = True


class UnusableWriter:
    def __init__(self, path: Path, _fps: float, _size: tuple[int, int]) -> None:
        self.path = path
        self.released = False

    def isOpened(self) -> bool:
        return False

    def write(self, frame: np.ndarray) -> None:
        raise AssertionError("write should not be called")

    def release(self) -> None:
        self.released = True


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
    ticks = iter([0.0, 0.0, 0.05, 0.10, 0.25])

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


def test_record_scan_raises_when_capture_produces_no_frames(tmp_path: Path) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    scan_paths.ensure()
    settings = CaptureSettings(duration_seconds=0.2, fps=5.0, frame_width=8, frame_height=6)
    capture = FakeCapture([])

    with pytest.raises(RuntimeError, match="no frames"):
        record_scan(
            scan_paths=scan_paths,
            settings=settings,
            capture_factory=lambda _index: capture,
            writer_factory=lambda path, fps, size: FakeWriter(path, fps, size),
            monotonic=lambda: 0.0,
        )

    assert capture.released


def test_record_scan_raises_when_capture_fails_before_duration(tmp_path: Path) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    scan_paths.ensure()
    settings = CaptureSettings(duration_seconds=0.5, fps=5.0, frame_width=8, frame_height=6)
    capture = FakeCapture([np.full((6, 8, 3), fill_value=1, dtype=np.uint8)], fail_after_reads=1)

    with pytest.raises(RuntimeError, match="camera read failed"):
        record_scan(
            scan_paths=scan_paths,
            settings=settings,
            capture_factory=lambda _index: capture,
            writer_factory=lambda path, fps, size: FakeWriter(path, fps, size),
            monotonic=lambda: 0.0,
        )

    assert capture.released


def test_record_scan_uses_actual_frame_dimensions(tmp_path: Path) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    scan_paths.ensure()
    settings = CaptureSettings(duration_seconds=0.2, fps=5.0, frame_width=8, frame_height=6)
    frames = [
        np.full((4, 6, 3), fill_value=1, dtype=np.uint8),
        np.full((4, 6, 3), fill_value=2, dtype=np.uint8),
    ]
    capture = FakeCapture(frames)
    writer_calls: list[tuple[Path, float, tuple[int, int]]] = []

    def writer_factory(path: Path, fps: float, size: tuple[int, int]) -> FakeWriter:
        writer_calls.append((path, fps, size))
        return FakeWriter(path, fps, size)

    manifest = record_scan(
        scan_paths=scan_paths,
        settings=settings,
        capture_factory=lambda _index: capture,
        writer_factory=writer_factory,
        monotonic=iter([0.0, 0.0, 0.21]).__next__,
    )

    assert writer_calls[0][2] == (6, 4)
    assert manifest["frame_width"] == 6
    assert manifest["frame_height"] == 4
    assert manifest["frame_count"] == 2


def test_record_scan_releases_camera_when_writer_creation_fails(tmp_path: Path) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    scan_paths.ensure()
    settings = CaptureSettings(duration_seconds=0.2, fps=5.0, frame_width=8, frame_height=6)
    capture = FakeCapture([np.full((4, 6, 3), fill_value=1, dtype=np.uint8)])

    def writer_factory(_path: Path, _fps: float, _size: tuple[int, int]) -> FakeWriter:
        raise RuntimeError("writer failed")

    with pytest.raises(RuntimeError, match="writer failed"):
        record_scan(
            scan_paths=scan_paths,
            settings=settings,
            capture_factory=lambda _index: capture,
            writer_factory=writer_factory,
            monotonic=lambda: 0.0,
        )

    assert capture.released


def test_record_scan_raises_when_writer_is_unusable(tmp_path: Path) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    scan_paths.ensure()
    settings = CaptureSettings(duration_seconds=0.2, fps=5.0, frame_width=8, frame_height=6)
    capture = FakeCapture([np.full((4, 6, 3), fill_value=1, dtype=np.uint8)])
    writer = UnusableWriter(scan_paths.capture_dir / "raw.mp4", 5.0, (6, 4))

    with pytest.raises(RuntimeError, match="writer"):
        record_scan(
            scan_paths=scan_paths,
            settings=settings,
            capture_factory=lambda _index: capture,
            writer_factory=lambda path, fps, size: writer,
            monotonic=lambda: 0.0,
        )

    assert capture.released
    assert writer.released
