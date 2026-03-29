from __future__ import annotations

from dataclasses import dataclass, field
import os
import shlex
import sys
from pathlib import Path


class ConfigurationError(ValueError):
    pass


def _command_from_env(env_name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.getenv(env_name)
    if raw is None:
        return default
    if not raw.strip():
        raise ConfigurationError(f"{env_name} must not be empty or whitespace")
    try:
        command = tuple(shlex.split(raw))
    except ValueError as exc:
        raise ConfigurationError(f"{env_name} contains invalid shell quoting") from exc
    if not command or not command[0].strip():
        raise ConfigurationError(f"{env_name} must specify a command")
    return command


@dataclass(slots=True)
class CaptureSettings:
    duration_seconds: float = 12.0
    camera_index: int = 0
    fps: float = 30.0
    frame_width: int = 1280
    frame_height: int = 720


@dataclass(slots=True)
class ViewSelectionSettings:
    sample_stride: int = 3
    max_frames: int = 24
    min_blur_score: float = 30.0
    min_novelty_score: float = 0.08
    min_brightness: float = 30.0
    max_brightness: float = 225.0

    def __post_init__(self) -> None:
        if self.sample_stride <= 0:
            raise ValueError("sample_stride must be greater than 0")
        if self.max_frames <= 0:
            raise ValueError("max_frames must be greater than 0")


@dataclass(slots=True)
class SegmentationSettings:
    difference_threshold: int = 25
    min_mask_area_ratio: float = 0.01
    crop_padding_px: int = 16


@dataclass(slots=True)
class ToolchainSettings:
    da3_command: tuple[str, ...] = field(
        default_factory=lambda: _command_from_env(
            "DA3_COMMAND",
            (sys.executable, "-m", "da3_worker"),
        )
    )
    cadrille_command: tuple[str, ...] = field(
        default_factory=lambda: _command_from_env(
            "CADRILLE_COMMAND",
            (sys.executable, "-m", "cadrille_worker"),
        )
    )
    cad_recode_command: tuple[str, ...] = field(
        default_factory=lambda: _command_from_env(
            "CAD_RECODE_COMMAND",
            (sys.executable, "-m", "cad_recode_worker"),
        )
    )


@dataclass(slots=True)
class PipelineSettings:
    scans_root: Path
    capture: CaptureSettings = field(default_factory=CaptureSettings)
    views: ViewSelectionSettings = field(default_factory=ViewSelectionSettings)
    segmentation: SegmentationSettings = field(default_factory=SegmentationSettings)
    toolchain: ToolchainSettings = field(default_factory=ToolchainSettings)
