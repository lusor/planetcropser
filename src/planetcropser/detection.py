"""Visible-limb circle detection for astronomical video frames."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .ser import SerHeader, decode_frame


@dataclass(frozen=True)
class Disk:
    x: float
    y: float
    radius: float
    extent: float | None = None
    clipped: bool = False

    @property
    def crop_radius(self) -> float:
        return self.extent if self.extent is not None else self.radius


def _gray(frame: bytes, header: SerHeader) -> np.ndarray:
    image = decode_frame(frame, header)
    if header.channels == 1:
        return image
    code = cv2.COLOR_RGB2GRAY if header.color_id == 100 else cv2.COLOR_BGR2GRAY
    return cv2.cvtColor(image, code)


def is_fully_inside_frame(disk: Disk, width: int, height: int) -> bool:
    if disk.clipped:
        return False
    return (
        disk.x - disk.radius >= 0
        and disk.y - disk.radius >= 0
        and disk.x + disk.radius <= width - 1
        and disk.y + disk.radius <= height - 1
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
