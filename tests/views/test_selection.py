import cv2
import numpy as np

from turntable_scanner.settings import ViewSelectionSettings
from turntable_scanner.views.selection import select_candidate_frames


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

    assert [item["source_index"] for item in selected] == [1, 2]
