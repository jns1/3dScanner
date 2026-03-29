import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from turntable_scanner.artifacts import ScanPaths
from turntable_scanner.settings import ViewSelectionSettings
from turntable_scanner.views.selection import select_candidate_frames, select_views_from_video


def _write_capture_artifacts(
    scan_paths: ScanPaths,
    frames: list[np.ndarray],
    timestamps: list[float],
) -> None:
    scan_paths.ensure()
    video_path = scan_paths.capture_dir / "raw.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        5.0,
        (frames[0].shape[1], frames[0].shape[0]),
    )
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()

    manifest = {
        "scan_id": scan_paths.scan_id,
        "video_path": str(video_path),
        "frame_count": len(frames),
        "fps": 5.0,
        "frame_width": frames[0].shape[1],
        "frame_height": frames[0].shape[0],
        "timestamps": timestamps,
    }
    (scan_paths.capture_dir / "capture_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sample_stride", 0),
        ("sample_stride", -1),
        ("max_frames", 0),
        ("max_frames", -3),
    ],
)
def test_view_selection_settings_rejects_non_positive_values(field: str, value: int) -> None:
    with pytest.raises(ValueError, match=field):
        ViewSelectionSettings(**{field: value})


def test_select_candidate_frames_prefers_sharp_and_novel_frames() -> None:
    base = np.zeros((80, 80, 3), dtype=np.uint8)

    frame_a = base.copy()
    cv2.rectangle(frame_a, (8, 20), (28, 60), (255, 255, 255), -1)

    frame_b = cv2.GaussianBlur(frame_a, (21, 21), 0)

    frame_c = base.copy()
    cv2.rectangle(frame_c, (48, 20), (68, 60), (255, 255, 255), -1)

    selected = select_candidate_frames(
        frames=[frame_b, frame_a, frame_c],
        timestamps=[0.0, 0.1, 0.2],
        settings=ViewSelectionSettings(
            sample_stride=1,
            max_frames=2,
            min_blur_score=25.0,
            min_novelty_score=0.05,
        ),
    )

    assert [item["capture_index"] for item in selected] == [1, 2]


def test_select_views_from_video_fails_when_capture_cannot_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    scan_paths.ensure()
    (scan_paths.capture_dir / "capture_manifest.json").write_text(
        json.dumps({"timestamps": [0.0], "frame_count": 1}),
        encoding="utf-8",
    )

    class FakeCapture:
        released = False

        def isOpened(self) -> bool:
            return False

        def read(self) -> tuple[bool, np.ndarray | None]:
            raise AssertionError("read should not be called")

        def release(self) -> None:
            self.released = True

    capture = FakeCapture()
    monkeypatch.setattr("turntable_scanner.views.selection.cv2.VideoCapture", lambda _path: capture)

    with pytest.raises(RuntimeError, match="could not open"):
        select_views_from_video(
            scan_paths=scan_paths,
            settings=ViewSelectionSettings(sample_stride=1, max_frames=1),
        )

    assert capture.released


def test_select_views_from_video_fails_when_no_frames_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    scan_paths.ensure()
    (scan_paths.capture_dir / "capture_manifest.json").write_text(
        json.dumps({"timestamps": [0.0], "frame_count": 1}),
        encoding="utf-8",
    )

    class FakeCapture:
        released = False

        def isOpened(self) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            return False, None

        def release(self) -> None:
            self.released = True

    capture = FakeCapture()
    monkeypatch.setattr("turntable_scanner.views.selection.cv2.VideoCapture", lambda _path: capture)

    with pytest.raises(RuntimeError, match="no frames"):
        select_views_from_video(
            scan_paths=scan_paths,
            settings=ViewSelectionSettings(sample_stride=1, max_frames=1),
        )

    assert capture.released


def test_select_views_from_video_fails_when_decode_stops_mid_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    scan_paths.ensure()
    (scan_paths.capture_dir / "capture_manifest.json").write_text(
        json.dumps({"timestamps": [0.0, 0.2], "frame_count": 2}),
        encoding="utf-8",
    )

    class FakeCapture:
        released = False

        def isOpened(self) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            if not hasattr(self, "_returned_frame"):
                self._returned_frame = True
                return True, np.full((24, 24, 3), fill_value=80, dtype=np.uint8)
            return False, None

        def release(self) -> None:
            self.released = True

    capture = FakeCapture()
    monkeypatch.setattr("turntable_scanner.views.selection.cv2.VideoCapture", lambda _path: capture)

    with pytest.raises(RuntimeError, match="failed after 1 frames"):
        select_views_from_video(
            scan_paths=scan_paths,
            settings=ViewSelectionSettings(sample_stride=1, max_frames=1, min_blur_score=0.0),
        )

    assert capture.released


def test_select_views_from_video_fails_when_png_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    frames = [
        np.full((24, 24, 3), fill_value=value, dtype=np.uint8)
        for value in (40, 80)
    ]
    _write_capture_artifacts(scan_paths, frames, [0.0, 0.2])

    monkeypatch.setattr("turntable_scanner.views.selection.cv2.imwrite", lambda *_args: False)

    with pytest.raises(RuntimeError, match="could not write"):
        select_views_from_video(
            scan_paths=scan_paths,
            settings=ViewSelectionSettings(sample_stride=1, max_frames=1, min_blur_score=0.0),
        )

    assert not (scan_paths.selected_views_dir / "selection_manifest.json").exists()


def test_select_views_from_video_writes_selected_artifacts_with_capture_indices(
    tmp_path: Path,
) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    frames = [
        np.full((24, 24, 3), fill_value=value, dtype=np.uint8)
        for value in (40, 80, 120, 160)
    ]
    timestamps = [0.0, 0.1, 0.2, 0.3]
    _write_capture_artifacts(scan_paths, frames, timestamps)

    selected = select_views_from_video(
        scan_paths=scan_paths,
        settings=ViewSelectionSettings(
            sample_stride=2,
            max_frames=2,
            min_blur_score=0.0,
            min_novelty_score=0.0,
        ),
    )

    assert [item["capture_index"] for item in selected] == [0, 2]
    assert [item["timestamp"] for item in selected] == [0.0, 0.2]
    assert all(Path(item["frame_path"]).exists() for item in selected)

    manifest_path = scan_paths.selected_views_dir / "selection_manifest.json"
    assert manifest_path.exists()
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == selected


def test_select_views_from_video_replaces_stale_selected_artifacts_on_rerun(
    tmp_path: Path,
) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    frames = [
        np.full((24, 24, 3), fill_value=value, dtype=np.uint8)
        for value in (40, 80, 120, 160)
    ]
    timestamps = [0.0, 0.1, 0.2, 0.3]
    _write_capture_artifacts(scan_paths, frames, timestamps)

    first_selection = select_views_from_video(
        scan_paths=scan_paths,
        settings=ViewSelectionSettings(
            sample_stride=1,
            max_frames=2,
            min_blur_score=0.0,
            min_novelty_score=0.0,
        ),
    )
    assert len(first_selection) == 2

    second_selection = select_views_from_video(
        scan_paths=scan_paths,
        settings=ViewSelectionSettings(
            sample_stride=1,
            max_frames=1,
            min_blur_score=0.0,
            min_novelty_score=0.0,
        ),
    )

    selected_dir = scan_paths.selected_views_dir / "selected"
    png_files = sorted(selected_dir.glob("frame_*.png"))

    assert len(second_selection) == 1
    assert [path.name for path in png_files] == ["frame_0000.png"]
    assert (selected_dir / "frame_0001.png").exists() is False
    assert json.loads(
        (scan_paths.selected_views_dir / "selection_manifest.json").read_text(encoding="utf-8")
    ) == second_selection


def test_select_views_from_video_clears_old_artifacts_when_rerun_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    frames = [
        np.full((24, 24, 3), fill_value=value, dtype=np.uint8)
        for value in (40, 80, 120, 160)
    ]
    timestamps = [0.0, 0.1, 0.2, 0.3]
    _write_capture_artifacts(scan_paths, frames, timestamps)

    first_selection = select_views_from_video(
        scan_paths=scan_paths,
        settings=ViewSelectionSettings(
            sample_stride=1,
            max_frames=2,
            min_blur_score=0.0,
            min_novelty_score=0.0,
        ),
    )
    assert len(first_selection) == 2

    manifest_path = scan_paths.selected_views_dir / "selection_manifest.json"
    assert manifest_path.exists()
    first_manifest_text = manifest_path.read_text(encoding="utf-8")
    first_png_names = sorted(
        path.name for path in (scan_paths.selected_views_dir / "selected").glob("frame_*.png")
    )

    monkeypatch.setattr("turntable_scanner.views.selection.cv2.imwrite", lambda *_args: False)

    with pytest.raises(RuntimeError, match="could not write"):
        select_views_from_video(
            scan_paths=scan_paths,
            settings=ViewSelectionSettings(
                sample_stride=1,
                max_frames=1,
                min_blur_score=0.0,
                min_novelty_score=0.0,
            ),
        )

    selected_dir = scan_paths.selected_views_dir / "selected"
    assert selected_dir.exists()
    assert sorted(path.name for path in selected_dir.glob("frame_*.png")) == first_png_names
    assert manifest_path.read_text(encoding="utf-8") == first_manifest_text


def test_select_views_from_video_preserves_previous_publish_when_manifest_publish_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    frames = [
        np.full((24, 24, 3), fill_value=value, dtype=np.uint8)
        for value in (40, 80, 120, 160)
    ]
    timestamps = [0.0, 0.1, 0.2, 0.3]
    _write_capture_artifacts(scan_paths, frames, timestamps)

    first_selection = select_views_from_video(
        scan_paths=scan_paths,
        settings=ViewSelectionSettings(
            sample_stride=1,
            max_frames=2,
            min_blur_score=0.0,
            min_novelty_score=0.0,
        ),
    )
    first_manifest_path = scan_paths.selected_views_dir / "selection_manifest.json"
    first_manifest_text = first_manifest_path.read_text(encoding="utf-8")
    first_png_names = sorted(
        path.name for path in (scan_paths.selected_views_dir / "selected").glob("frame_*.png")
    )
    assert len(first_selection) == 2

    original_replace = Path.replace

    def failing_replace(self: Path, target: Path) -> Path:
        if self.name == "selection_manifest.json.staging" and target.name == "selection_manifest.json":
            raise RuntimeError("manifest publish failed")
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", failing_replace)

    with pytest.raises(RuntimeError, match="manifest publish failed"):
        select_views_from_video(
            scan_paths=scan_paths,
            settings=ViewSelectionSettings(
                sample_stride=1,
                max_frames=1,
                min_blur_score=0.0,
                min_novelty_score=0.0,
            ),
        )

    selected_dir = scan_paths.selected_views_dir / "selected"
    assert selected_dir.exists()
    assert sorted(path.name for path in selected_dir.glob("frame_*.png")) == first_png_names
    assert first_manifest_path.read_text(encoding="utf-8") == first_manifest_text
