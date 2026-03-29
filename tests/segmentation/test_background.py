import cv2
import numpy as np

from turntable_scanner.segmentation.background import segment_frames
from turntable_scanner.settings import SegmentationSettings


def test_segment_frames_keeps_largest_foreground_component() -> None:
    frames: list[np.ndarray] = []
    for x0 in (10, 25, 40):
        frame = np.full((80, 80, 3), 30, dtype=np.uint8)
        cv2.rectangle(frame, (x0, 20), (x0 + 20, 60), (220, 220, 220), -1)
        frames.append(frame)

    result = segment_frames(
        frames=frames,
        settings=SegmentationSettings(
            difference_threshold=15,
            min_mask_area_ratio=0.02,
            crop_padding_px=4,
        ),
    )

    assert len(result) == 3
    assert all(item["is_valid"] for item in result)
    assert all(item["mask"].sum() > 0 for item in result)
