from pathlib import Path
import shutil

import cv2
import numpy as np
import pytest

from turntable_scanner.artifacts import ScanPaths
from turntable_scanner.segmentation.background import segment_selected_views
from turntable_scanner.settings import SegmentationSettings


def _write_selected_frames(scan_paths: ScanPaths, frames: list[np.ndarray]) -> None:
    selected_dir = scan_paths.selected_views_dir / "selected"
    selected_dir.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(frames):
        output_path = selected_dir / f"frame_{index:04d}.png"
        assert cv2.imwrite(str(output_path), frame)


def _make_frames(values: list[int]) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    for x0, value in enumerate(values):
        frame = np.full((80, 80, 3), 30, dtype=np.uint8)
        cv2.rectangle(frame, (10 + x0 * 8, 20), (30 + x0 * 8, 55), (value, value, value), -1)
        frames.append(frame)
    return frames


def test_segment_selected_views_publishes_and_replaces_stale_artifacts_on_rerun(
    tmp_path: Path,
) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    first_frames = _make_frames([220, 220, 220])
    _write_selected_frames(scan_paths, first_frames)

    first_records = segment_selected_views(
        scan_paths=scan_paths,
        settings=SegmentationSettings(
            difference_threshold=15,
            min_mask_area_ratio=0.01,
            crop_padding_px=4,
        ),
    )

    selected_dir = scan_paths.selected_views_dir / "selected"
    shutil.rmtree(selected_dir)
    _write_selected_frames(scan_paths, _make_frames([220, 220]))

    second_records = segment_selected_views(
        scan_paths=scan_paths,
        settings=SegmentationSettings(
            difference_threshold=15,
            min_mask_area_ratio=0.01,
            crop_padding_px=4,
        ),
    )

    mask_dir = scan_paths.segmented_dir / "masks"
    masked_dir = scan_paths.segmented_dir / "masked"
    manifest_path = scan_paths.segmented_dir / "segmentation_manifest.json"

    assert len(first_records) == 3
    assert len(second_records) == 2
    assert [path.name for path in sorted(mask_dir.glob("frame_*.png"))] == [
        "frame_0000.png",
        "frame_0001.png",
    ]
    assert [path.name for path in sorted(masked_dir.glob("frame_*.png"))] == [
        "frame_0000.png",
        "frame_0001.png",
    ]
    assert not (mask_dir / "frame_0002.png").exists()
    assert not (masked_dir / "frame_0002.png").exists()
    assert manifest_path.exists()
    assert len(second_records) == len(list(mask_dir.glob("frame_*.png")))


def test_segment_selected_views_raises_when_no_selected_pngs(tmp_path: Path) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    (scan_paths.selected_views_dir / "selected").mkdir(parents=True, exist_ok=True)

    with pytest.raises(RuntimeError, match="no selected PNGs"):
        segment_selected_views(
            scan_paths=scan_paths,
            settings=SegmentationSettings(),
        )


def test_segment_selected_views_raises_when_selected_png_cannot_be_read(
    tmp_path: Path,
) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    selected_dir = scan_paths.selected_views_dir / "selected"
    selected_dir.mkdir(parents=True, exist_ok=True)

    good_frame = np.full((80, 80, 3), 30, dtype=np.uint8)
    assert cv2.imwrite(str(selected_dir / "frame_0000.png"), good_frame)
    (selected_dir / "frame_0001.png").write_text("not a png", encoding="utf-8")

    with pytest.raises(RuntimeError, match="could not read selected PNG"):
        segment_selected_views(
            scan_paths=scan_paths,
            settings=SegmentationSettings(),
        )


@pytest.mark.parametrize("failure_point", ["mask", "masked"])
def test_segment_selected_views_raises_when_artifact_write_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_point: str,
) -> None:
    scan_paths = ScanPaths.from_root(tmp_path, "scan-001")
    _write_selected_frames(scan_paths, _make_frames([220]))

    call_count = 0
    original_imwrite = cv2.imwrite

    def failing_imwrite(path: str, image: np.ndarray) -> bool:
        nonlocal call_count
        call_count += 1
        if failure_point == "mask" and call_count == 1:
            return False
        if failure_point == "masked" and call_count == 2:
            return False
        return original_imwrite(path, image)

    monkeypatch.setattr("turntable_scanner.segmentation.background.cv2.imwrite", failing_imwrite)

    with pytest.raises(RuntimeError, match="could not write"):
        segment_selected_views(
            scan_paths=scan_paths,
            settings=SegmentationSettings(
                difference_threshold=15,
                min_mask_area_ratio=0.01,
                crop_padding_px=4,
            ),
        )

    assert not (scan_paths.segmented_dir / "segmentation_manifest.json").exists()
    assert not (scan_paths.segmented_dir / "masks").exists()
    assert not (scan_paths.segmented_dir / "masked").exists()
