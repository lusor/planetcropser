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
) -> tuple[Detection | None, str | None]:
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8, copy=False), connectivity=8
    )
    if count <= 1:
        return None, "no pixels are above the blackpoint threshold"

    min_area = max(1, min_size * min_size // 4)
    areas = stats[1:, cv2.CC_STAT_AREA]
    valid_labels = np.flatnonzero(areas >= min_area) + 1
    if not valid_labels.size:
        return None, (
            "all bright components are smaller than the minimum area "
            f"({min_area} px\N{SUPERSCRIPT TWO})"
        )

    candidate_areas = areas[valid_labels - 1]
    largest_index = int(np.argmax(candidate_areas))
    label = int(valid_labels[largest_index])
    if len(candidate_areas) > 1:
        largest_two = np.partition(candidate_areas, -2)[-2:]
        if largest_two.max() <= 2 * largest_two.min():
            first, second = sorted((int(value) for value in largest_two), reverse=True)
            return None, (
                "two bright components have comparable area "
                f"({first} and {second} px\N{SUPERSCRIPT TWO})"
            )

    left, top, width, height, _ = stats[label, :5]
    center_x = left + width / 2.0
    center_y = top + height / 2.0
    size = max(width, height)
    box = f"{int(width)}x{int(height)} px"
    if size < min_size:
        return None, (
            f"detected box {box} is smaller than the minimum dimension "
            f"({min_size} px)"
        )
    if max_size is not None and size > max_size:
        return None, (
            f"detected box {box} is larger than the maximum dimension "
            f"({max_size} px)"
        )
    if previous is not None:
        separation = np.hypot(center_x - previous.x, center_y - previous.y)
        if separation > previous.size:
            return None, (
                f"detected box moved {separation:.1f} px from the previous box "
                f"(limit {previous.size:.1f} px)"
            )
        change = size_change_percent / 100.0
        if (
            size < previous.size * (1.0 - change)
            or size > previous.size * (1.0 + change)
        ):
            percent = (size / previous.size - 1.0) * 100.0
            return None, (
                f"detected box size changed from {previous.size:g} to {size} px "
                f"({percent:+.1f}%, limit ±{size_change_percent:g}%)"
            )

    clipped = (
        left <= 0
        or top <= 0
        or left + width >= header.width
        or top + height >= header.height
    )
    return (
        Detection(
            float(center_x),
            float(center_y),
            float(width),
            float(height),
            clipped=bool(clipped),
        ),
        None,
    )


def detect_blackpoint_disk(
    frame: bytes,
    header: SerHeader,
    previous: Detection | None = None,
    min_size: int = 4,
    max_size: int | None = None,
    blackpoint_percent: float = 10.0,
    size_change_percent: float = 15.0,
    *,
    _failure_reasons: list[str] | None = None,
) -> Detection | None:
    """Detect the dominant bright object above a percentage of frame maximum."""
    if not np.isfinite(blackpoint_percent) or not 0 < blackpoint_percent < 100:
        raise ValueError("Blackpoint percent must be greater than 0 and less than 100")
    if not np.isfinite(size_change_percent) or not 0 <= size_change_percent < 100:
        raise ValueError("Size change percent must be at least 0 and less than 100")
    gray = _gray(frame, header)
    maximum = gray.max()
    if maximum <= 0:
        if _failure_reasons is not None:
            _failure_reasons.append("frame has no nonzero pixels")
        return None
    threshold = maximum * (blackpoint_percent / 100.0)
    mask = gray > threshold
    found, reason = _detect_box_from_mask(
        mask, header, previous, min_size, max_size, size_change_percent
    )
    if reason is not None and _failure_reasons is not None:
        _failure_reasons.append(reason)
    return found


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
                failure_reasons: list[str] = []
                found = detect_blackpoint_disk(
                    frame,
                    header,
                    previous,
                    min_size,
                    max_size,
                    blackpoint_percent,
                    size_change_percent,
                    _failure_reasons=failure_reasons,
                )
                clipped = found is not None and not is_fully_inside_frame(
                    found, header.width, header.height
                )
                if clipped:
                    with tqdm.external_write_mode():
                        logger.warning(
                            "Dropping %sframe %d: detected box is clipped by the frame edge",
                            f"{frame_label} " if frame_label else "",
                            frame_index,
                        )
                elif found is None:
                    reason = (
                        failure_reasons[0]
                        if failure_reasons
                        else "target was not recognized"
                    )
                    with tqdm.external_write_mode():
                        logger.warning(
                            "Dropping %sframe %d: %s",
                            f"{frame_label} " if frame_label else "",
                            frame_index,
                            reason,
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
