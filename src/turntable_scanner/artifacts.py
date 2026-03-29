from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PureWindowsPath


@dataclass(slots=True)
class ScanPaths:
    scan_id: str
    scan_dir: Path
    capture_dir: Path
    selected_views_dir: Path
    segmented_dir: Path
    reconstruction_dir: Path
    cad_dir: Path
    validation_dir: Path

    @classmethod
    def from_root(cls, root: Path, scan_id: str) -> "ScanPaths":
        scan_path = Path(scan_id)
        windows_scan_path = PureWindowsPath(scan_id)
        if (
            not scan_id
            or scan_path == Path(".")
            or scan_path.is_absolute()
            or windows_scan_path.is_absolute()
            or any(part == ".." for part in scan_path.parts)
            or any(part == ".." for part in windows_scan_path.parts)
        ):
            raise ValueError("scan_id must be a relative path without traversal segments")
        scan_dir = root / scan_id
        return cls(
            scan_id=scan_id,
            scan_dir=scan_dir,
            capture_dir=scan_dir / "capture",
            selected_views_dir=scan_dir / "views",
            segmented_dir=scan_dir / "segmentation",
            reconstruction_dir=scan_dir / "reconstruction",
            cad_dir=scan_dir / "cad",
            validation_dir=scan_dir / "validation",
        )

    def ensure(self) -> None:
        for path in (
            self.scan_dir,
            self.capture_dir,
            self.selected_views_dir,
            self.segmented_dir,
            self.reconstruction_dir,
            self.cad_dir,
            self.validation_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
