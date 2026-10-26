"""Visible-limb circle detection for astronomical video frames."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable, Iterable
import logging
from typing import Literal

import cv2
import numpy as np
from tqdm import tqdm

from .ser import SerHeader, decode_frame

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Disk:
    x: float
    y: float
    radius: float
    extent: float | None = None
    clipped: bool = False
    box_width: float | None = None
    box_height: float | None = None

    @property
    def crop_radius(self) -> float:
        return self.extent if self.extent is not None else self.radius

    @property
    def crop_width(self) -> float:
        return self.box_width if self.box_width is not None else self.crop_radius * 2

    @property
    def crop_height(self) -> float:
        return self.box_height if self.box_height is not None else self.crop_radius * 2


def _gray(frame: bytes, header: SerHeader) -> np.ndarray:
    image = decode_frame(frame, header)
    if not image.dtype.isnative:
        image = image.astype(image.dtype.newbyteorder("="))
    if header.channels == 1:
        return image
    code = cv2.COLOR_RGB2GRAY if header.color_id == 100 else cv2.COLOR_BGR2GRAY
    return cv2.cvtColor(image, code)


def is_fully_inside_frame(disk: Disk, width: int, height: int) -> bool:
    if disk.clipped:
        return False
    half_width = disk.box_width / 2 if disk.box_width is not None else disk.radius
    half_height = disk.box_height / 2 if disk.box_height is not None else disk.radius
    return (
        disk.x - half_width >= 0
        and disk.y - half_height >= 0
        and disk.x + half_width <= width - 1
        and disk.y + half_height <= height - 1
    )


def _solid_core(normalized: np.ndarray, min_radius: int, max_radius: int) -> Disk | None:
    _, binary = cv2.threshold(normalized, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    binary[normalized < 8] = 0
    if not np.any(binary):
        return None
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    _, radius, _, center = cv2.minMaxLoc(distance)
    if radius < min_radius or radius > max_radius:
        return None

    ys, xs = np.nonzero(binary)
    radial_distance = np.hypot(xs - center[0], ys - center[1])
    ring_pixels = radial_distance > radius * 1.5
    farthest = float(radial_distance[ring_pixels].max()) if np.any(ring_pixels) else radius
    ring_signature = False
    ring_clipped = False
    if farthest >= radius * 2.5:
        angles = np.arctan2(ys[ring_pixels] - center[1], xs[ring_pixels] - center[0])
        sectors = np.unique(((angles + np.pi) * (12 / (2 * np.pi))).astype(int) % 12)
        ring_signature = any((sector + 6) % 12 in sectors for sector in sectors)
        if ring_signature:
            ring_xs = xs[ring_pixels]
            ring_ys = ys[ring_pixels]
            ring_clipped = bool(
                np.any((ring_xs == 0) | (ring_xs == normalized.shape[1] - 1))
                or np.any((ring_ys == 0) | (ring_ys == normalized.shape[0] - 1))
            )

    return Disk(
        float(center[0]),
        float(center[1]),
        float(radius),
        farthest if ring_signature else None,
        ring_clipped,
    )


def _interior_brightness(gray: np.ndarray, disk: Disk) -> float:
    center_x = int(round(disk.x))
    center_y = int(round(disk.y))
    radius = max(1, int(round(disk.radius * 0.7)))
    x0 = max(0, center_x - radius)
    x1 = min(gray.shape[1], center_x + radius + 1)
    y0 = max(0, center_y - radius)
    y1 = min(gray.shape[0], center_y + radius + 1)
    y, x = np.ogrid[y0:y1, x0:x1]
    inner = (x - disk.x) ** 2 + (y - disk.y) ** 2 <= radius**2
    return float(np.mean(gray[y0:y1, x0:x1][inner]))


def _radius_matches_track(disk: Disk, previous: Disk) -> bool:
    return previous.radius * 0.5 <= disk.radius <= previous.radius * 2.0


def _detect_ringed_bright_component(
    normalized: np.ndarray,
    header: SerHeader,
    min_radius: int,
    max_radius: int | None,
    previous: Disk | None,
) -> Disk | None:
    otsu, _ = cv2.threshold(normalized, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    border_width = max(1, round(min(header.width, header.height) * 0.02))
    border = np.concatenate(
        (
            normalized[:border_width].ravel(),
            normalized[-border_width:].ravel(),
            normalized[:, :border_width].ravel(),
            normalized[:, -border_width:].ravel(),
        )
    )
    threshold_offset = 40 if np.percentile(border, 99) > 20 else 0
    threshold = min(255, otsu + threshold_offset)
    bright = normalized >= threshold
    count, labels, stats, centers = cv2.connectedComponentsWithStats(bright.astype(np.uint8))
    if count <= 1:
        return None

    label = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    left, top, width, height = stats[label, :4]
    short_side = min(header.width, header.height)
    if (
        min(width, height) < max(2 * min_radius, short_side * 0.15)
        or max(width, height) / min(width, height) < 1.05
    ):
        return None
    center_x, center_y = centers[label]
    separation = (
        np.hypot(center_x - previous.x, center_y - previous.y)
        if previous is not None
        else None
    )
    continues_previous_ring = (
        previous is not None
        and previous.extent is not None
        and separation is not None
        and separation <= previous.radius
    )
    if previous is not None and separation is not None and separation <= previous.radius:
        center_x = previous.x * 0.75 + center_x * 0.25
        center_y = previous.y * 0.75 + center_y * 0.25
    ys, xs = np.nonzero(labels == label)
    if not len(xs):
        return None
    radial_distance = np.hypot(xs - center_x, ys - center_y)
    extent = float(np.percentile(radial_distance, 99))

    radius = float(min(width, height) * 0.375)
    if extent < radius * 1.8 and not continues_previous_ring:
        return None
    if radius < min_radius or (max_radius is not None and radius > max_radius):
        return None

    clipped = left == 0 or top == 0 or left + width >= header.width or top + height >= header.height
    return Disk(float(center_x), float(center_y), radius, extent, bool(clipped))


def detect_disk(
    frame: bytes,
    header: SerHeader,
    previous: Disk | None = None,
    min_radius: int = 2,
    max_radius: int | None = None,
) -> Disk | None:
    gray = _gray(frame, header)
    low, high = np.percentile(gray, (1, 99.8))
    if high <= low:
        return None
    normalized = np.clip((gray.astype(np.float32) - low) * (255.0 / (high - low)), 0, 255)
    normalized = normalized.astype(np.uint8)
    normalized = cv2.GaussianBlur(normalized, (5, 5), 1.0)
    short_side = min(header.width, header.height)
    upper_radius = max_radius or max(2, short_side // 2)
    solid = _solid_core(normalized, min_radius, upper_radius)
    circles = cv2.HoughCircles(
        normalized,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(4, short_side * 0.25),
        param1=100,
        param2=22,
        minRadius=max(2, min_radius),
        maxRadius=upper_radius,
    )
    if circles is None:
        if solid is not None and (previous is None or _radius_matches_track(solid, previous)):
            return solid
        return None
    candidates = [Disk(float(x), float(y), float(radius)) for x, y, radius in circles[0]]
    if previous is not None:
        candidates = [candidate for candidate in candidates if _radius_matches_track(candidate, previous)]
    if not candidates:
        if solid is not None and (previous is None or _radius_matches_track(solid, previous)):
            return solid
        return None
    brightnesses = [_interior_brightness(gray, disk) for disk in candidates]
    brightest = max(brightnesses)
    near_brightest = [
        disk
        for disk, brightness in zip(candidates, brightnesses)
        if brightness >= brightest - max(2.0, brightest * 0.02)
    ]
    if previous is None:
        circle = max(near_brightest, key=lambda disk: disk.radius)
    else:
        circle = min(
            near_brightest,
            key=lambda disk: ((disk.x - previous.x) ** 2 + (disk.y - previous.y) ** 2) ** 0.5
            + abs(disk.radius - previous.radius) * 0.5,
        )
    if (
        solid is not None
        and solid.extent is not None
        and (previous is None or _radius_matches_track(solid, previous))
    ):
        separation = np.hypot(circle.x - solid.x, circle.y - solid.y)
        radius_ratio = circle.radius / solid.radius
        if separation <= solid.radius * 0.75 or (
            radius_ratio >= 2.5 and separation >= solid.radius * 2.5
        ):
            return solid
    return circle


def _detect_box_from_mask(
    mask: np.ndarray,
    header: SerHeader,
    previous: Disk | None = None,
    min_radius: int = 2,
    max_radius: int | None = None,
) -> Disk | None:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8, copy=False), connectivity=8
    )
    if count <= 1:
        return None

    areas = stats[1:, cv2.CC_STAT_AREA]
    valid_labels = np.flatnonzero(areas >= min_radius * min_radius) + 1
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
    radius = max(width, height) / 2.0
    if radius < min_radius or (max_radius is not None and radius > max_radius):
        return None
    if previous is not None:
        separation = np.hypot(center_x - previous.x, center_y - previous.y)
        if separation > previous.radius * 2.0:
            return None
        if radius < previous.radius * 0.5 or radius > previous.radius * 2.0:
            return None

    clipped = (
        left <= 0
        or top <= 0
        or left + width >= header.width
        or top + height >= header.height
    )
    return Disk(
        float(center_x),
        float(center_y),
        float(radius),
        clipped=bool(clipped),
        box_width=float(width),
        box_height=float(height),
    )


def detect_box_disk(
    frame: bytes,
    header: SerHeader,
    previous: Disk | None = None,
    min_radius: int = 2,
    max_radius: int | None = None,
) -> Disk | None:
    """Detect a single dominant bright object using Otsu thresholding."""
    gray = _gray(frame, header)
    _, thresholded = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return _detect_box_from_mask(
        thresholded, header, previous, min_radius, max_radius
    )


def detect_blackpoint_disk(
    frame: bytes,
    header: SerHeader,
    previous: Disk | None = None,
    min_radius: int = 2,
    max_radius: int | None = None,
    blackpoint_percent: float = 10.0,
) -> Disk | None:
    """Detect the dominant bright object above a percentage of frame maximum."""
    if not np.isfinite(blackpoint_percent) or not 0 < blackpoint_percent < 100:
        raise ValueError("Blackpoint percent must be greater than 0 and less than 100")
    gray = _gray(frame, header)
    maximum = gray.max()
    if maximum <= 0:
        return None
    threshold = maximum * (blackpoint_percent / 100.0)
    mask = gray > threshold
    return _detect_box_from_mask(
        mask, header, previous, min_radius, max_radius
    )


def detect_bright_disk(
    frame: bytes,
    header: SerHeader,
    previous: Disk | None = None,
    min_radius: int = 2,
    max_radius: int | None = None,
) -> Disk | None:
    """Detect a bright disk or ringed target without resizing the frame."""
    gray = _gray(frame, header)
    low, high = np.percentile(gray, (1, 99.8))
    if high <= low:
        return None
    normalized = np.clip(
        (gray.astype(np.float32) - low) * (255.0 / (high - low)), 0, 255
    ).astype(np.uint8)
    detection_gray = cv2.GaussianBlur(normalized, (0, 0), 2.0)
    ringed = _detect_ringed_bright_component(
        detection_gray, header, min_radius, max_radius, previous
    )
    if ringed is not None and (previous is None or _radius_matches_track(ringed, previous)):
        return ringed

    _, thresholded = cv2.threshold(
        detection_gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )
    mask = thresholded.astype(np.uint8, copy=False)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        return None

    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    brightness_sums = np.bincount(labels.ravel(), weights=gray.ravel(), minlength=count)[1:]
    means = brightness_sums / np.maximum(areas, 1)
    radii = np.sqrt(areas / np.pi)
    valid = radii >= min_radius
    if max_radius is not None:
        valid &= radii <= max_radius
    if previous is not None:
        valid &= (radii >= previous.radius * 0.5) & (radii <= previous.radius * 2.0)
    if not np.any(valid):
        return None

    valid_labels = np.flatnonzero(valid) + 1
    largest_radius = float(radii[valid].max())
    valid_labels = [
        int(label)
        for label in valid_labels
        if radii[label - 1] >= max(min_radius, largest_radius * 0.5)
    ]
    if not valid_labels:
        return None
    if previous is None:
        label = max(valid_labels, key=lambda item: (means[item - 1], areas[item - 1]))
    else:
        brightest = max(means[item - 1] for item in valid_labels)
        near_brightest = [
            item for item in valid_labels if means[item - 1] >= brightest - max(2.0, brightest * 0.02)
        ]
        label = min(
            near_brightest,
            key=lambda item: (
                (centers[item, 0] - previous.x) ** 2 + (centers[item, 1] - previous.y) ** 2
            ) ** 0.5,
        )

    x = int(stats[label, cv2.CC_STAT_LEFT])
    y = int(stats[label, cv2.CC_STAT_TOP])
    width = int(stats[label, cv2.CC_STAT_WIDTH])
    height = int(stats[label, cv2.CC_STAT_HEIGHT])
    component = (labels[y : y + height, x : x + width] == label).astype(np.uint8)
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, True)
    circularity = 4.0 * np.pi * cv2.contourArea(contour) / max(perimeter * perimeter, 1.0)
    if circularity < 0.08 or max(width, height) / max(1, min(width, height)) > 2.0:
        return None
    (center_x, center_y), radius = cv2.minEnclosingCircle(contour)
    center_x += x
    center_y += y
    if radius < min_radius or (max_radius is not None and radius > max_radius):
        return None
    fitted = Disk(
        float(center_x),
        float(center_y),
        float(radius),
        clipped=x == 0 or y == 0 or x + width >= header.width or y + height >= header.height,
    )
    if previous is not None and not _radius_matches_track(fitted, previous):
        return None
    return fitted


def detect_file_frames(
    frame_factory: Callable[[], Iterable[bytes]],
    header: SerHeader,
    *,
    frame_count: int | None,
    min_radius: int,
    max_radius: int | None,
    strategy: Literal["blackpoint", "box", "bright", "circle"] = "blackpoint",
    blackpoint_percent: float = 10.0,
    frame_label: str = "",
    progress_label: str = "Detecting target",
) -> tuple[list[Disk | None], list[bool], str]:
    """Detect one file with a single explicitly selected strategy."""
    strategies = {
        "blackpoint": ("blackpoint threshold", detect_blackpoint_disk),
        "box": ("box", detect_box_disk),
        "bright": ("bright regions", detect_bright_disk),
        "circle": ("circle search", detect_disk),
    }
    try:
        strategy_name, detector = strategies[strategy]
    except KeyError as exc:
        raise ValueError(f"Unknown detection strategy: {strategy}") from exc
    if not np.isfinite(blackpoint_percent) or not 0 < blackpoint_percent < 100:
        raise ValueError("Blackpoint percent must be greater than 0 and less than 100")

    disks: list[Disk | None] = []
    clipped_frames: list[bool] = []
    previous = None
    frame_source = frame_factory()
    try:
        with tqdm(
            frame_source,
            total=frame_count,
            desc=f"{progress_label} ({strategy_name})",
            unit="frame",
        ) as frames:
            for frame_index, frame in enumerate(frames, start=1):
                if strategy == "blackpoint":
                    found = detector(
                        frame,
                        header,
                        previous,
                        min_radius,
                        max_radius,
                        blackpoint_percent,
                    )
                else:
                    found = detector(frame, header, previous, min_radius, max_radius)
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
                disks.append(None if clipped else found)
                clipped_frames.append(clipped)
                if found is not None and not clipped:
                    previous = found
    finally:
        close = getattr(frame_source, "close", None)
        if close is not None:
            close()
    return disks, clipped_frames, strategy_name


def fill_missing_disks(disks: list[Disk | None]) -> list[Disk]:
    known = [index for index, disk in enumerate(disks) if disk is not None]
    if not known:
        raise ValueError("No planetary disk detected in any frame")
    result: list[Disk] = []
    for index, disk in enumerate(disks):
        if disk is not None:
            result.append(disk)
            continue
        before = max((item for item in known if item < index), default=None)
        after = min((item for item in known if item > index), default=None)
        if before is None:
            result.append(disks[after])
        elif after is None:
            result.append(disks[before])
        else:
            left = disks[before]
            right = disks[after]
            fraction = (index - before) / (after - before)
            result.append(
                Disk(
                    left.x + (right.x - left.x) * fraction,
                    left.y + (right.y - left.y) * fraction,
                    left.radius + (right.radius - left.radius) * fraction,
                    (
                        left.crop_radius + (right.crop_radius - left.crop_radius) * fraction
                        if left.extent is not None or right.extent is not None
                        else None
                    ),
                )
            )
    return result
