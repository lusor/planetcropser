"""Bright-object box detection for astronomical video frames."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import cv2
import numpy as np
from tqdm import tqdm

from .ser import SerHeader, decode_frame

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Detection:
    x: float
    y: float
    width: float
    height: float
    clipped: bool = False

    @property
    def size(self) -> float:
        return max(self.width, self.height)


def _gray(frame: bytes, header: SerHeader) -> np.ndarray:
    image = decode_frame(frame, header)
    if not image.dtype.isnative:
        image = image.astype(image.dtype.newbyteorder("="))
    if header.channels == 1:
        return image
    code = cv2.COLOR_RGB2GRAY if header.color_id == 100 else cv2.COLOR_BGR2GRAY
    return cv2.cvtColor(image, code)


def is_fully_inside_frame(detection: Detection, width: int, height: int) -> bool:
    if detection.clipped:
        return False
    half_width = detection.width / 2
    half_height = detection.height / 2
    return (
        detection.x - half_width >= 0
        and detection.y - half_height >= 0
        and detection.x + half_width <= width - 1
        and detection.y + half_height <= height - 1
    )


def _detect_box_from_mask(
    mask: np.ndarray,
    header: SerHeader,
    previous: Detection | None = None,
    min_size: int = 4,
    max_size: int | None = None,
    size_change_percent: float = 15.0,
) -> Detection | None:
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8, copy=False), connectivity=8
    )
    if count <= 1:
        return None

    min_area = max(1, min_size * min_size // 4)
    areas = stats[1:, cv2.CC_STAT_AREA]
    valid_labels = np.flatnonzero(areas >= min_area) + 1
    if not valid_labels.size:
        return None

    candidate_areas = areas[valid_labels - 1]
    largest_index = int(np.argmax(candidate_areas))
    label = int(valid_labels[largest_index])
    if len(candidate_areas) > 1:
        largest_two = np.partition(candidate_areas, -2)[-2:]
        if largest_two.max() <= 2 * largest_two.min():
            return None

    left, top, width, height, _ = stats[label, :5]
    center_x = left + width / 2.0
    center_y = top + height / 2.0
    size = max(width, height)
    if size < min_size or (max_size is not None and size > max_size):
        return None
    if previous is not None:
        separation = np.hypot(center_x - previous.x, center_y - previous.y)
        if separation > previous.size:
            return None
        change = size_change_percent / 100.0
        if (
            size < previous.size * (1.0 - change)
            or size > previous.size * (1.0 + change)
        ):
            return None

    clipped = (
        left <= 0
        or top <= 0
        or left + width >= header.width
        or top + height >= header.height
    )
    return Detection(
        float(center_x),
        float(center_y),
        float(width),
        float(height),
        clipped=bool(clipped),
    )


def detect_blackpoint_disk(
    frame: bytes,
    header: SerHeader,
    previous: Detection | None = None,
    min_size: int = 4,
    max_size: int | None = None,
    blackpoint_percent: float = 10.0,
    size_change_percent: float = 15.0,
) -> Detection | None:
    """Detect the dominant bright object above a percentage of frame maximum."""
    if not np.isfinite(blackpoint_percent) or not 0 < blackpoint_percent < 100:
        raise ValueError("Blackpoint percent must be greater than 0 and less than 100")
    if not np.isfinite(size_change_percent) or not 0 <= size_change_percent < 100:
        raise ValueError("Size change percent must be at least 0 and less than 100")
    gray = _gray(frame, header)
    maximum = gray.max()
    if maximum <= 0:
        return None
    threshold = maximum * (blackpoint_percent / 100.0)
    mask = gray > threshold
    return _detect_box_from_mask(
        mask, header, previous, min_size, max_size, size_change_percent
    )


def detect_file_frames(
    frame_factory: Callable[[], Iterable[bytes]],
    header: SerHeader,
    *,
    frame_count: int | None,
    min_size: int = 4,
    max_size: int | None = None,
    blackpoint_percent: float = 10.0,
    size_change_percent: float = 15.0,
    frame_label: str = "",
    progress_label: str = "Detecting target",
) -> tuple[list[Detection | None], list[bool]]:
    """Detect bright objects in every frame of a file."""
    if not np.isfinite(blackpoint_percent) or not 0 < blackpoint_percent < 100:
        raise ValueError("Blackpoint percent must be greater than 0 and less than 100")
    if not np.isfinite(size_change_percent) or not 0 <= size_change_percent < 100:
        raise ValueError("Size change percent must be at least 0 and less than 100")

    detections: list[Detection | None] = []
    clipped_frames: list[bool] = []
    previous = None
    frame_source = frame_factory()
    try:
        with tqdm(
            frame_source,
            total=frame_count,
            desc=f"{progress_label} (blackpoint threshold)",
            unit="frame",
        ) as frames:
            for frame_index, frame in enumerate(frames, start=1):
                found = detect_blackpoint_disk(
                    frame,
                    header,
                    previous,
                    min_size,
                    max_size,
                    blackpoint_percent,
                    size_change_percent,
                )
                clipped = found is not None and not is_fully_inside_frame(
                    found, header.width, header.height
                )
                if clipped:
                    with tqdm.external_write_mode():
                        logger.warning(
                            "Dropping %sframe %d: planet or rings are clipped by the frame edge",
                            f"{frame_label} " if frame_label else "",
                            frame_index,
                        )
                elif found is None:
                    with tqdm.external_write_mode():
                        logger.warning(
                            "Dropping %sframe %d: target was not recognized",
                            f"{frame_label} " if frame_label else "",
                            frame_index,
                        )
                detections.append(None if clipped else found)
                clipped_frames.append(clipped)
                if found is not None and not clipped:
                    previous = found
    finally:
        close = getattr(frame_source, "close", None)
        if close is not None:
            close()
    return detections, clipped_frames
