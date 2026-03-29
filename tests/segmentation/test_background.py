import cv2
import numpy as np

from turntable_scanner.segmentation.background import segment_frames
from turntable_scanner.settings import SegmentationSettings


def test_segment_frames_keeps_largest_foreground_component() -> None:
    background = np.full((80, 80, 3), 30, dtype=np.uint8)
    foreground = background.copy()
    cv2.rectangle(foreground, (10, 20), (35, 55), (220, 220, 220), -1)
    cv2.rectangle(foreground, (50, 25), (58, 33), (220, 220, 220), -1)
    frames = [background.copy(), foreground, background.copy()]

    result = segment_frames(
        frames=frames,
        settings=SegmentationSettings(
            difference_threshold=15,
            min_mask_area_ratio=0.01,
            crop_padding_px=4,
        ),
    )

    assert len(result) == 3
    assert result[1]["is_valid"]
    assert result[1]["mask"].sum() > 0
    assert result[1]["mask"][18:57, 8:38].sum() > 0
    assert result[1]["mask"][23:35, 48:61].sum() == 0
    assert result[0]["is_valid"] is False
    assert result[0]["mask"].sum() == 0
    assert result[2]["is_valid"] is False
    assert result[2]["mask"].sum() == 0


def test_segment_frames_returns_empty_mask_when_no_foreground_exists() -> None:
    frames = [np.full((80, 80, 3), 30, dtype=np.uint8) for _ in range(3)]

    result = segment_frames(
        frames=frames,
        settings=SegmentationSettings(
            difference_threshold=15,
            min_mask_area_ratio=0.01,
            crop_padding_px=4,
        ),
    )

    assert len(result) == 3
    assert all(item["is_valid"] is False for item in result)
    assert all(item["bbox"] is None for item in result)
    assert all(item["mask"].sum() == 0 for item in result)
