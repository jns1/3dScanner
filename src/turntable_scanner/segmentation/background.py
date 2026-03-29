from __future__ import annotations

import json

import cv2
import numpy as np

from turntable_scanner.artifacts import ScanPaths
from turntable_scanner.settings import SegmentationSettings


def segment_frames(
    frames: list[np.ndarray],
    settings: SegmentationSettings,
) -> list[dict[str, object]]:
    background = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
    kernel = np.ones((5, 5), dtype=np.uint8)
    segmented: list[dict[str, object]] = []

    for frame in frames:
        diff = cv2.absdiff(frame, background)
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        mask = (diff_gray > settings.difference_threshold).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask)
        largest_label = 0
        largest_area = 0
        for label_id in range(1, num_labels):
            area = int(stats[label_id, cv2.CC_STAT_AREA])
            if area > largest_area:
                largest_area = area
                largest_label = label_id

        if largest_area == 0:
            empty_mask = np.zeros_like(mask, dtype=np.uint8)
            segmented.append({"mask": empty_mask, "is_valid": False, "bbox": None})
            continue

        clean_mask = np.where(labels == largest_label, 255, 0).astype(np.uint8)
        y_indices, x_indices = np.where(clean_mask > 0)
        x0 = max(int(x_indices.min()) - settings.crop_padding_px, 0)
        x1 = min(int(x_indices.max()) + settings.crop_padding_px, frame.shape[1] - 1)
        y0 = max(int(y_indices.min()) - settings.crop_padding_px, 0)
        y1 = min(int(y_indices.max()) + settings.crop_padding_px, frame.shape[0] - 1)
        area_ratio = float(np.count_nonzero(clean_mask) / clean_mask.size)

        segmented.append(
            {
                "mask": clean_mask,
                "is_valid": area_ratio >= settings.min_mask_area_ratio,
                "bbox": [x0, y0, x1, y1],
            }
        )

    return segmented


def segment_selected_views(
    scan_paths: ScanPaths,
    settings: SegmentationSettings,
) -> list[dict[str, object]]:
    selected_dir = scan_paths.selected_views_dir / "selected"
    mask_dir = scan_paths.segmented_dir / "masks"
    masked_dir = scan_paths.segmented_dir / "masked"
    mask_dir.mkdir(parents=True, exist_ok=True)
    masked_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = sorted(selected_dir.glob("frame_*.png"))
    frames = [cv2.imread(str(path)) for path in frame_paths]
    segmented = segment_frames(frames=frames, settings=settings)
    records: list[dict[str, object]] = []

    for path, item, frame in zip(frame_paths, segmented, frames, strict=True):
        stem = path.stem
        mask_path = mask_dir / f"{stem}.png"
        masked_path = masked_dir / f"{stem}.png"
        cv2.imwrite(str(mask_path), item["mask"])
        masked = cv2.bitwise_and(frame, frame, mask=item["mask"])
        cv2.imwrite(str(masked_path), masked)
        records.append(
            {
                "frame_path": str(path),
                "mask_path": str(mask_path),
                "masked_path": str(masked_path),
                "is_valid": item["is_valid"],
                "bbox": item["bbox"],
            }
        )

    (scan_paths.segmented_dir / "segmentation_manifest.json").write_text(
        json.dumps(records, indent=2),
        encoding="utf-8",
    )
    return records
