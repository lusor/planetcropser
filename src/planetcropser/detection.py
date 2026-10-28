"""Bright-object box detection for astronomical video frames."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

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
    estimated: bool = False

    @property
    def size(self) -> float:
        return max(self.width, self.height)


@dataclass(frozen=True)
class _DetectionAttempt:
    detection: Detection | None = None
    reason: str | None = None
    candidate: Detection | None = None
    use_candidate_size: bool = True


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


def _box_detection(stats: np.ndarray, label: int, header: SerHeader) -> Detection:
    left, top, width, height, _ = stats[label, :5]
    center_x = left + width / 2.0
    center_y = top + height / 2.0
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


def _detect_box_from_mask(
    mask: np.ndarray,
    header: SerHeader,
    previous: Detection | None = None,
    min_size: int = 4,
    max_size: int | None = None,
    size_change_percent: float = 15.0,
) -> _DetectionAttempt:
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8, copy=False), connectivity=8
    )
    if count <= 1:
        return _DetectionAttempt(reason="no pixels are above the blackpoint threshold")

    min_area = max(1, min_size * min_size // 4)
    areas = stats[1:, cv2.CC_STAT_AREA]
    valid_labels = np.flatnonzero(areas >= min_area) + 1
    if not valid_labels.size:
        label = int(np.argmax(areas)) + 1
        return _DetectionAttempt(
            reason=(
                "all bright components are smaller than the minimum area "
                f"({min_area} px\N{SUPERSCRIPT TWO})"
            ),
            candidate=_box_detection(stats, label, header),
        )

    candidate_areas = areas[valid_labels - 1]
    largest_index = int(np.argmax(candidate_areas))
    label = int(valid_labels[largest_index])
    candidate = _box_detection(stats, label, header)
    if len(candidate_areas) > 1:
        largest_two = np.partition(candidate_areas, -2)[-2:]
        if largest_two.max() <= 2 * largest_two.min():
            first, second = sorted((int(value) for value in largest_two), reverse=True)
            return _DetectionAttempt(
                reason=(
                    "two bright components have comparable area "
                    f"({first} and {second} px\N{SUPERSCRIPT TWO})"
                ),
                candidate=candidate,
            )

    size = candidate.size
    box = f"{int(candidate.width)}x{int(candidate.height)} px"
    if size < min_size:
        return _DetectionAttempt(
            reason=(
                f"detected box {box} is smaller than the minimum dimension "
                f"({min_size} px)"
            ),
            candidate=candidate,
        )
    if max_size is not None and size > max_size:
        return _DetectionAttempt(
            reason=(
                f"detected box {box} is larger than the maximum dimension "
                f"({max_size} px)"
            ),
            candidate=candidate,
            use_candidate_size=False,
        )
    if previous is not None:
        change = size_change_percent / 100.0
        if (
            size < previous.size * (1.0 - change)
            or size > previous.size * (1.0 + change)
        ):
            percent = (size / previous.size - 1.0) * 100.0
            return _DetectionAttempt(
                reason=(
                    f"detected box size changed from {previous.size:g} to {size:g} px "
                    f"({percent:+.1f}%, limit ±{size_change_percent:g}%)"
                ),
                candidate=candidate,
                use_candidate_size=False,
            )

    return _DetectionAttempt(detection=candidate)


def detect_blackpoint_disk(
    frame: bytes,
    header: SerHeader,
    previous: Detection | None = None,
    min_size: int = 4,
    max_size: int | None = None,
    blackpoint_percent: float = 10.0,
    size_change_percent: float = 15.0,
    *,
    _attempts: list[_DetectionAttempt] | None = None,
) -> Detection | None:
    """Detect the dominant bright object above a percentage of frame maximum."""
    if not np.isfinite(blackpoint_percent) or not 0 < blackpoint_percent < 100:
        raise ValueError("Blackpoint percent must be greater than 0 and less than 100")
    if not np.isfinite(size_change_percent) or not 0 <= size_change_percent < 100:
        raise ValueError("Size change percent must be at least 0 and less than 100")
    gray = _gray(frame, header)
    maximum = gray.max()
    if maximum <= 0:
        attempt = _DetectionAttempt(reason="frame has no nonzero pixels")
    else:
        threshold = maximum * (blackpoint_percent / 100.0)
        mask = gray > threshold
        attempt = _detect_box_from_mask(
            mask, header, previous, min_size, max_size, size_change_percent
        )
    if _attempts is not None:
        _attempts.append(attempt)
    return attempt.detection


def _fill_rejected_detections(
    detections: list[Detection | None],
    attempts: list[_DetectionAttempt | None],
    clipped_frames: list[bool],
) -> list[Detection | None]:
    valid_indices = [
        index for index, detection in enumerate(detections) if detection is not None
    ]
    if not valid_indices:
        return detections
    first_valid = detections[valid_indices[0]]
    assert first_valid is not None

    filled = list(detections)
    previous_valid = None
    for index, detection in enumerate(detections):
        if detection is not None:
            previous_valid = detection
            continue
        attempt = attempts[index] if index < len(attempts) else None
        if clipped_frames[index]:
            candidate = attempt.detection if attempt is not None else None
        else:
            candidate = attempt.candidate if attempt is not None else None
        if candidate is not None:
            if attempt is not None and attempt.use_candidate_size:
                filled[index] = replace(candidate, estimated=True)
            else:
                size_source = previous_valid if previous_valid is not None else first_valid
                filled[index] = Detection(
                    candidate.x,
                    candidate.y,
                    size_source.width,
                    size_source.height,
                    clipped=candidate.clipped,
                    estimated=True,
                )
        else:
            size_source = previous_valid if previous_valid is not None else first_valid
            filled[index] = replace(size_source, estimated=True)
    return filled


def detect_file_frames(
    frame_factory: Callable[[], Iterable[bytes]],
    header: SerHeader,
    *,
    frame_count: int | None,
    min_size: int = 4,
    max_size: int | None = None,
    blackpoint_percent: float = 10.0,
    size_change_percent: float = 15.0,
    keep_all: bool = False,
    frame_label: str = "",
    progress_label: str = "Detecting target",
) -> tuple[list[Detection | None], list[bool]]:
    """Detect bright objects in every frame of a file."""
    if not np.isfinite(blackpoint_percent) or not 0 < blackpoint_percent < 100:
        raise ValueError("Blackpoint percent must be greater than 0 and less than 100")
    if not np.isfinite(size_change_percent) or not 0 <= size_change_percent < 100:
        raise ValueError("Size change percent must be at least 0 and less than 100")

    detections: list[Detection | None] = []
    attempts: list[_DetectionAttempt | None] = []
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
                frame_attempts: list[_DetectionAttempt] = []
                found = detect_blackpoint_disk(
                    frame,
                    header,
                    previous,
                    min_size,
                    max_size,
                    blackpoint_percent,
                    size_change_percent,
                    _attempts=frame_attempts,
                )
                attempt = frame_attempts[0] if frame_attempts else None
                attempts.append(attempt)
                clipped = found is not None and not is_fully_inside_frame(
                    found, header.width, header.height
                )
                action = "Keeping" if keep_all else "Dropping"
                if clipped:
                    with tqdm.external_write_mode():
                        logger.warning(
                            "%s %sframe %d: detected box is clipped by the frame edge",
                            action,
                            f"{frame_label} " if frame_label else "",
                            frame_index,
                        )
                elif found is None:
                    reason = (
                        attempt.reason
                        if attempt is not None and attempt.reason
                        else "target was not recognized"
                    )
                    with tqdm.external_write_mode():
                        logger.warning(
                            "%s %sframe %d: %s",
                            action,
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
    if keep_all:
        detections = _fill_rejected_detections(detections, attempts, clipped_frames)
    return detections, clipped_frames
