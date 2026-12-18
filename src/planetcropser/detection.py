"""Bright-object box detection for astronomical video frames."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

import cv2
import numpy as np
from tqdm import tqdm

from .eclipse_stats import EclipseFrameDiagnostic
from .ser import SerHeader, decode_frame

logger = logging.getLogger(__name__)

# Raw 2x2 layouts keyed by SER color ID; entries are R, G, B channel indices.
BAYER_CHANNELS = {
    8: ((0, 1), (1, 2)),  # RGGB
    9: ((1, 2), (0, 1)),  # GBRG
    10: ((1, 0), (2, 1)),  # GRBG
    11: ((2, 1), (1, 0)),  # BGGR
}
BAYER_IDS = tuple(BAYER_CHANNELS)
_BAYER_CODES_BY_LAYOUT = {
    ((0, 1), (1, 2)): cv2.COLOR_BayerBG2BGR,
    ((1, 2), (0, 1)): cv2.COLOR_BayerGB2BGR,
    ((1, 0), (2, 1)): cv2.COLOR_BayerGR2BGR,
    ((2, 1), (1, 0)): cv2.COLOR_BayerRG2BGR,
}
BAYER_CODES = {
    color_id: _BAYER_CODES_BY_LAYOUT[layout]
    for color_id, layout in BAYER_CHANNELS.items()
}
_ECLIPSE_RADIUS_CHANGE_PERCENT = 3.0
_ECLIPSE_COARSE_ANGLES = 24
_ECLIPSE_COARSE_RADIUS_STEP = 2.0
_ECLIPSE_SEARCH_BAND_PERCENT = 10.0
_ECLIPSE_SEARCH_BAND_MIN_PX = 4.0
_ECLIPSE_RECENTER_OFFSET_PERCENT = 3.0
_ECLIPSE_RECENTER_OFFSET_MIN_PX = 2.0
_ECLIPSE_CLUSTER_TOLERANCE_PERCENT = 2.0
_ECLIPSE_CENTER_RING_FRACTIONS = (0.1, 0.2, 0.35, 0.5)
_ECLIPSE_CENTER_MIN_SEPARATION_FRACTION = 0.1
_ECLIPSE_MIN_ARC_DEGREES = 90.0
_ECLIPSE_EDGE_BRIGHTNESS_PERCENTILE = 95.0
_ECLIPSE_EDGE_MIN_BRIGHTNESS_RATIO = 0.5
_ECLIPSE_BOX_MARGIN_PX = 2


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
class CircleDetection:
    x: float
    y: float
    radius: float
    arc_degrees: float

    @property
    def size(self) -> float:
        return self.radius * 2.0


@dataclass(frozen=True)
class _DetectionAttempt:
    detection: Detection | None = None
    reason: str | None = None
    candidate: Detection | None = None
    use_candidate_size: bool = True


@dataclass(frozen=True)
class _CircleAttempt:
    circle: CircleDetection | None = None
    fitted: CircleDetection | None = None
    reason: str | None = None
    radius_rejected: bool = False
    arc_rejected: bool = False
    arc_change_rejected: bool = False
    contrast: float | None = None
    residual: float | None = None
    inliers: int | None = None
    points: int | None = None


@dataclass(frozen=True)
class _CircleCandidate:
    circle: CircleDetection
    inliers: int
    points: int
    residual: float
    contrast: float
    sampling_center: tuple[float, float] | None = None


@dataclass(frozen=True)
class _CenterHypothesis:
    center: tuple[float, float]
    radius: float
    spread: float
    coverage: float
    score: float


@dataclass(frozen=True)
class _EdgeSamples:
    points: np.ndarray
    scores: np.ndarray
    contrasts: np.ndarray
    columns: np.ndarray


def _gray(frame: bytes, header: SerHeader) -> np.ndarray:
    image = decode_frame(frame, header)
    if not image.dtype.isnative:
        image = image.astype(image.dtype.newbyteorder("="))
    if header.color_id in BAYER_IDS:
        image = cv2.cvtColor(image, BAYER_CODES[header.color_id])
    elif header.channels == 1:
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


def _gray8(frame: bytes, header: SerHeader) -> np.ndarray:
    gray = _gray(frame, header)
    if gray.dtype == np.uint8:
        return gray
    shift = max(0, header.pixel_depth - 8)
    if shift:
        gray = np.right_shift(gray, shift)
    return gray.astype(np.uint8, copy=False)


def _fit_circle(
    points: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[float, float, float] | None:
    x = points[:, 0].astype(np.float64)
    y = points[:, 1].astype(np.float64)
    matrix = np.column_stack((2.0 * x, 2.0 * y, np.ones_like(x)))
    values = x * x + y * y
    if weights is not None:
        scale = np.sqrt(np.asarray(weights, dtype=np.float64))
        matrix = matrix * scale[:, None]
        values = values * scale
    try:
        solution, *_ = np.linalg.lstsq(matrix, values, rcond=None)
    except np.linalg.LinAlgError:
        return None
    center_x, center_y, constant = solution
    radius_squared = constant + center_x * center_x + center_y * center_y
    if not np.isfinite(radius_squared) or radius_squared <= 0:
        return None
    return float(center_x), float(center_y), float(math.sqrt(radius_squared))


def _circle_inlier_tolerance(radius_max: float) -> float:
    return max(1.5, min(6.0, 0.02 * radius_max))


def _ransac_circle(
    points: np.ndarray,
    scores: np.ndarray,
    radius_min: float,
    radius_max: float,
    box_center: tuple[float, float],
    box_size: float,
) -> tuple[CircleDetection, np.ndarray, float] | None:
    count = len(points)
    if count < 3:
        return None
    tolerance = _circle_inlier_tolerance(radius_max)
    max_center_distance = box_size * 1.5
    best: tuple[float, float, float, np.ndarray] | None = None
    best_inliers = -1
    generator = np.random.default_rng(0)
    iterations = 160 if count <= 128 else 96
    for _ in range(iterations):
        indices = generator.choice(count, 3, replace=False)
        fitted = _fit_circle(points[indices])
        if fitted is None:
            continue
        center_x, center_y, radius = fitted
        if not (radius_min * 0.5 <= radius <= radius_max * 1.5):
            continue
        if math.hypot(
            center_x - box_center[0], center_y - box_center[1]
        ) > max_center_distance:
            continue
        residual = np.abs(
            np.hypot(points[:, 0] - center_x, points[:, 1] - center_y) - radius
        )
        inliers = residual <= tolerance
        inlier_count = int(inliers.sum())
        if inlier_count > best_inliers:
            best_inliers = inlier_count
            best = (center_x, center_y, radius, inliers)
    if best is None:
        fitted = _fit_circle(points, scores)
        if fitted is None:
            return None
        center_x, center_y, radius = fitted
        residual = np.abs(
            np.hypot(points[:, 0] - center_x, points[:, 1] - center_y) - radius
        )
        best = (center_x, center_y, radius, residual <= tolerance)
    center_x, center_y, radius, inliers = best
    for _ in range(2):
        if int(inliers.sum()) < 3:
            break
        fitted = _fit_circle(points[inliers], scores[inliers])
        if fitted is None:
            break
        center_x, center_y, radius = fitted
        residual = np.abs(
            np.hypot(points[:, 0] - center_x, points[:, 1] - center_y) - radius
        )
        inliers = residual <= max(1.0, tolerance * 0.75)
    if int(inliers.sum()) < 3:
        return None
    residual = np.abs(
        np.hypot(points[:, 0] - center_x, points[:, 1] - center_y) - radius
    )
    return (
        CircleDetection(center_x, center_y, radius, 0.0),
        inliers,
        float(np.median(residual[inliers])),
    )


def _local_contrast_edges(
    image: np.ndarray,
    center: tuple[float, float],
    box: tuple[int, int, int, int],
    radius_min: float,
    radius_max: float,
    *,
    min_inside: float,
    min_contrast: float = 0.03,
    angles: np.ndarray | None = None,
    radius_step: float = 1.0,
) -> _EdgeSamples | None:
    left, top, right, bottom = box
    if radius_max <= radius_min:
        return None
    radii = np.arange(radius_min, radius_max + radius_step * 0.5, radius_step)
    if len(radii) < 3:
        return None
    if angles is None:
        angles = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False)
    cosine = np.cos(angles)[None, :]
    sine = np.sin(angles)[None, :]
    radius_grid = radii[:, None]
    offset = np.clip(radius_grid * 0.02, 1.0, 4.0)
    inner_radius = np.maximum(0.0, radius_grid - offset)
    outer_radius = radius_grid + offset
    center_x, center_y = center
    inner = cv2.remap(
        image,
        (center_x + inner_radius * cosine).astype(np.float32),
        (center_y + inner_radius * sine).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float64)
    outer = cv2.remap(
        image,
        (center_x + outer_radius * cosine).astype(np.float32),
        (center_y + outer_radius * sine).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float64)
    drop = inner - outer
    contrast = drop / (inner + outer + 1.0)
    score = np.maximum(drop, 0.0) * contrast
    limb_x = center_x + radius_grid * cosine
    limb_y = center_y + radius_grid * sine
    valid = (
        (limb_x >= left)
        & (limb_x <= right)
        & (limb_y >= top)
        & (limb_y <= bottom)
        & (inner >= min_inside)
    )
    score = np.where(valid, score, -1.0)
    contrast = np.where(valid, contrast, -1.0)
    best_indices = np.argmax(score, axis=0)
    columns = np.arange(angles.size)
    best_scores = score[best_indices, columns]
    best_contrasts = contrast[best_indices, columns]
    previous_indices = np.clip(best_indices - 1, 0, len(radii) - 1)
    next_indices = np.clip(best_indices + 1, 0, len(radii) - 1)
    previous_scores = score[previous_indices, columns]
    next_scores = score[next_indices, columns]
    denominator = previous_scores - 2.0 * best_scores + next_scores
    offsets = np.zeros_like(best_scores)
    stable = np.abs(denominator) > 1e-12
    offsets[stable] = (
        0.5
        * (previous_scores[stable] - next_scores[stable])
        / denominator[stable]
    )
    offsets = np.clip(offsets, -1.0, 1.0)
    best_radii = radii[best_indices] + offsets
    keep = (best_scores > 0.0) & (best_contrasts >= min_contrast)
    if not np.any(keep):
        return None
    points = np.column_stack(
        (
            center_x + best_radii[keep] * cosine[0, keep],
            center_y + best_radii[keep] * sine[0, keep],
        )
    )
    return _EdgeSamples(
        points,
        best_scores[keep],
        best_contrasts[keep],
        columns[keep],
    )


def _edge_arc_degrees(
    samples: _EdgeSamples,
    inliers: np.ndarray,
    *,
    max_gap_degrees: int = 1,
) -> float:
    columns = np.unique(samples.columns[inliers])
    if not columns.size:
        return 0.0
    extended = np.r_[columns, columns[0] + 360]
    gaps = np.diff(extended) - 1
    bridged = gaps[(gaps > 0) & (gaps <= max_gap_degrees)].sum()
    return float(columns.size + bridged)


def _box_angular_interval(
    center: tuple[float, float],
    box: tuple[int, int, int, int],
) -> tuple[float, float]:
    left, top, right, bottom = box
    center_x, center_y = center
    if left <= center_x <= right and top <= center_y <= bottom:
        return 0.0, 2.0 * math.pi
    corners = ((left, top), (right, top), (right, bottom), (left, bottom))
    angles = sorted(
        math.atan2(corner_y - center_y, corner_x - center_x) % (2.0 * math.pi)
        for corner_x, corner_y in corners
    )
    gaps = [
        (angles[(index + 1) % 4] - angles[index]) % (2.0 * math.pi)
        for index in range(4)
    ]
    largest_gap = max(range(4), key=lambda index: gaps[index])
    start = angles[(largest_gap + 1) % 4]
    span = 2.0 * math.pi - gaps[largest_gap]
    return start, span


def _angular_samples(
    center: tuple[float, float],
    box: tuple[int, int, int, int],
    count: int,
) -> tuple[np.ndarray, float]:
    start, span = _box_angular_interval(center, box)
    if span >= 2.0 * math.pi - 1e-9:
        return np.linspace(0.0, 2.0 * math.pi, count, endpoint=False), 360.0
    if span <= 1e-9:
        return np.empty(0, dtype=np.float64), 0.0
    angles = np.linspace(start, start + span, count, endpoint=True)
    return angles, math.degrees(span)


def _angular_coverage_degrees(
    points: np.ndarray,
    center: tuple[float, float],
) -> float:
    if len(points) < 2:
        return 0.0
    center_x, center_y = center
    angles = np.sort(
        np.mod(
            np.arctan2(points[:, 1] - center_y, points[:, 0] - center_x),
            2.0 * math.pi,
        )
    )
    gaps = np.diff(np.concatenate((angles, [angles[0] + 2.0 * math.pi])))
    return math.degrees(2.0 * math.pi - float(gaps.max()))


def _eclipse_center_candidates(
    box: Detection,
    previous: CircleDetection | None,
    previous_box: Detection | None,
) -> tuple[list[tuple[float, float]], float]:
    box_left = box.x - box.width / 2.0
    box_top = box.y - box.height / 2.0
    if previous is not None:
        if (
            previous_box is not None
            and previous_box.width > 0.0
            and previous_box.height > 0.0
        ):
            previous_left = previous_box.x - previous_box.width / 2.0
            previous_top = previous_box.y - previous_box.height / 2.0
            normalized_x = (previous.x - previous_left) / previous_box.width
            normalized_y = (previous.y - previous_top) / previous_box.height
            base = (
                box_left + normalized_x * box.width,
                box_top + normalized_y * box.height,
            )
        else:
            base = (previous.x, previous.y)
        expected_radius = previous.radius
    else:
        base = (box.x, box.y)
        expected_radius = max(2.0, 0.5 * max(box.width, box.height))

    candidates = [base]
    minimum_separation = max(
        1.0, _ECLIPSE_CENTER_MIN_SEPARATION_FRACTION * expected_radius
    )
    for fraction in _ECLIPSE_CENTER_RING_FRACTIONS:
        distance = max(2.0, fraction * expected_radius)
        for step in range(8):
            angle = step * math.pi / 4.0
            candidate = (
                base[0] + distance * math.cos(angle),
                base[1] + distance * math.sin(angle),
            )
            if all(
                math.hypot(
                    candidate[0] - existing[0], candidate[1] - existing[1]
                )
                >= minimum_separation
                for existing in candidates
            ):
                candidates.append(candidate)

    box_center = (box.x, box.y)
    if all(
        math.hypot(box_center[0] - existing[0], box_center[1] - existing[1])
        >= minimum_separation
        for existing in candidates
    ):
        candidates.append(box_center)
    return candidates, expected_radius


def _radius_cluster(
    points: np.ndarray,
    contrasts: np.ndarray,
    center: tuple[float, float],
    minimum_coverage: float,
    expected_radius: float,
) -> _CenterHypothesis | None:
    if len(points) < 6:
        return None
    center_x, center_y = center
    radii = np.hypot(points[:, 0] - center_x, points[:, 1] - center_y)
    tolerance = max(
        2.0,
        _ECLIPSE_CLUSTER_TOLERANCE_PERCENT / 100.0 * float(np.median(radii)),
    )
    best: _CenterHypothesis | None = None
    for radius in radii:
        inliers = np.abs(radii - radius) <= tolerance
        if int(inliers.sum()) < 6:
            continue
        cluster_radius = float(np.median(radii[inliers]))
        inliers = np.abs(radii - cluster_radius) <= tolerance
        if int(inliers.sum()) < 6:
            continue
        coverage = _angular_coverage_degrees(points[inliers], center)
        if coverage + 1e-6 < minimum_coverage:
            continue
        spread = 1.4826 * float(
            np.median(np.abs(radii[inliers] - cluster_radius))
        )
        score = float(contrasts[inliers].sum()) / max(1, len(radii))
        radius_error = abs(cluster_radius - expected_radius) / max(
            expected_radius, 1.0
        )
        score /= 1.0 + 2.0 * radius_error
        hypothesis = _CenterHypothesis(
            center,
            cluster_radius,
            spread,
            coverage,
            score,
        )
        if best is None or hypothesis.score > best.score:
            best = hypothesis
    return best


def _circle_candidate_from_edges(
    gray: np.ndarray,
    center: tuple[float, float],
    box_bounds: tuple[int, int, int, int],
    box_center: tuple[float, float],
    box_size: float,
    radius_min: float,
    radius_max: float,
    *,
    min_inside: float,
    angles: np.ndarray | None = None,
    radius_step: float = 1.0,
) -> _CircleCandidate | None:
    samples = _local_contrast_edges(
        gray,
        center,
        box_bounds,
        radius_min,
        radius_max,
        min_inside=min_inside,
        angles=angles,
        radius_step=radius_step,
    )
    if samples is None:
        return None
    fitted = _ransac_circle(
        samples.points,
        samples.scores,
        radius_min,
        radius_max,
        box_center,
        box_size,
    )
    if fitted is None:
        return None
    circle, inliers, residual = fitted
    arc = _edge_arc_degrees(samples, inliers)
    circle = CircleDetection(circle.x, circle.y, circle.radius, arc)
    inlier_count = int(inliers.sum())
    candidate_contrast = (
        float(np.median(samples.contrasts[inliers])) if inlier_count else 0.0
    )
    return _CircleCandidate(
        circle,
        inlier_count,
        len(samples.points),
        residual,
        candidate_contrast,
        center,
    )


def _circle_radius_band(radius: float) -> tuple[float, float]:
    band = max(
        _ECLIPSE_SEARCH_BAND_MIN_PX,
        _ECLIPSE_SEARCH_BAND_PERCENT / 100.0 * radius,
    )
    return max(2.0, radius - band), radius + band


def _candidate_with_recentered_arc(
    gray: np.ndarray,
    candidate: _CircleCandidate,
    box_bounds: tuple[int, int, int, int],
    *,
    min_inside: float,
) -> _CircleCandidate:
    circle = candidate.circle
    radius_min, radius_max = _circle_radius_band(circle.radius)
    samples = _local_contrast_edges(
        gray,
        (circle.x, circle.y),
        box_bounds,
        radius_min,
        radius_max,
        min_inside=min_inside,
    )
    if samples is None:
        return candidate
    residual = np.abs(
        np.hypot(
            samples.points[:, 0] - circle.x,
            samples.points[:, 1] - circle.y,
        )
        - circle.radius
    )
    inliers = residual <= _circle_inlier_tolerance(radius_max)
    inlier_count = int(inliers.sum())
    if inlier_count < 3:
        return candidate
    return _CircleCandidate(
        replace(
            circle,
            arc_degrees=_edge_arc_degrees(samples, inliers),
        ),
        inlier_count,
        len(samples.points),
        float(np.median(residual[inliers])),
        float(np.median(samples.contrasts[inliers])),
        candidate.sampling_center,
    )


def _refine_selected_candidate(
    gray: np.ndarray,
    candidate: _CircleCandidate,
    box_bounds: tuple[int, int, int, int],
    box_center: tuple[float, float],
    box_size: float,
    *,
    min_inside: float,
) -> _CircleCandidate:
    sampling_center = candidate.sampling_center
    if sampling_center is None:
        return candidate
    circle = candidate.circle
    offset = math.hypot(
        circle.x - sampling_center[0],
        circle.y - sampling_center[1],
    )
    offset_limit = max(
        _ECLIPSE_RECENTER_OFFSET_MIN_PX,
        _ECLIPSE_RECENTER_OFFSET_PERCENT / 100.0 * circle.radius,
    )
    chosen = candidate
    if offset > offset_limit:
        radius_min, radius_max = _circle_radius_band(circle.radius)
        second = _circle_candidate_from_edges(
            gray,
            (circle.x, circle.y),
            box_bounds,
            box_center,
            box_size,
            radius_min,
            radius_max,
            min_inside=min_inside,
        )
        if second is not None:
            chosen = second
    return _candidate_with_recentered_arc(
        gray,
        chosen,
        box_bounds,
        min_inside=min_inside,
    )


def _select_circle_candidate(
    candidates: list[_CircleCandidate],
    previous: CircleDetection | None,
    size_change_percent: float,
    expected_radius: float | None = None,
) -> _CircleCandidate | None:
    if not candidates:
        return None
    if expected_radius is None and previous is not None:
        expected_radius = previous.radius
    supported = [
        candidate
        for candidate in candidates
        if candidate.inliers >= max(6, int(0.2 * candidate.points))
    ]
    pool = supported or candidates

    def key(candidate: _CircleCandidate) -> tuple[bool, float, bool, float, float, float]:
        in_window = previous is None or abs(
            candidate.circle.radius - previous.radius
        ) <= previous.radius * _ECLIPSE_RADIUS_CHANGE_PERCENT / 100.0
        if expected_radius is not None and expected_radius > 0.0:
            radius_error = (
                abs(candidate.circle.radius - expected_radius) / expected_radius
            )
            adjusted_contrast = candidate.contrast / (1.0 + 2.0 * radius_error)
        else:
            adjusted_contrast = candidate.contrast
        arc_factor = math.sqrt(
            max(0.0, min(1.0, candidate.circle.arc_degrees / 360.0))
        )
        return (
            candidate.circle.arc_degrees >= _ECLIPSE_MIN_ARC_DEGREES,
            adjusted_contrast * arc_factor,
            in_window,
            candidate.inliers / max(1, candidate.points),
            candidate.circle.arc_degrees,
            -candidate.residual,
        )

    return max(pool, key=key)


def _circle_attempt_from_circle(
    candidate: _CircleCandidate | CircleDetection,
    previous: CircleDetection | None,
    size_change_percent: float,
) -> _CircleAttempt:
    if isinstance(candidate, _CircleCandidate):
        circle = candidate.circle
        metrics = {
            "contrast": candidate.contrast,
            "residual": candidate.residual,
            "inliers": candidate.inliers,
            "points": candidate.points,
        }
    else:
        circle = candidate
        metrics = {}
    if previous is not None:
        change = _ECLIPSE_RADIUS_CHANGE_PERCENT / 100.0
        if (
            circle.radius < previous.radius * (1.0 - change)
            or circle.radius > previous.radius * (1.0 + change)
        ):
            percent = (circle.radius / previous.radius - 1.0) * 100.0
            return _CircleAttempt(
                fitted=circle,
                radius_rejected=True,
                reason=(
                    f"detected circle radius changed from "
                    f"{previous.radius:g} to {circle.radius:g} px "
                    f"({percent:+.1f}%, limit "
                    f"±{_ECLIPSE_RADIUS_CHANGE_PERCENT:g}%)"
                ),
                **metrics,
            )
    if circle.arc_degrees < _ECLIPSE_MIN_ARC_DEGREES:
        return _CircleAttempt(
            fitted=circle,
            arc_rejected=True,
            reason=(
                f"detected circle has only {circle.arc_degrees:.0f}° of visible "
                f"arc (minimum {_ECLIPSE_MIN_ARC_DEGREES:g}°)"
            ),
            **metrics,
        )
    if previous is not None and previous.arc_degrees > 0.0:
        allowed = previous.arc_degrees * size_change_percent / 100.0
        arc_change = circle.arc_degrees - previous.arc_degrees
        if abs(arc_change) > allowed:
            percent = arc_change / previous.arc_degrees * 100.0
            return _CircleAttempt(
                fitted=circle,
                arc_change_rejected=True,
                reason=(
                    f"detected circle visible arc changed from "
                    f"{previous.arc_degrees:.0f}° to {circle.arc_degrees:.0f}° "
                    f"({percent:+.1f}%, limit ±{size_change_percent:g}%)"
                ),
                **metrics,
            )
    return _CircleAttempt(circle=circle, **metrics)


def _expand_box_bounds(
    box: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    margin: int = _ECLIPSE_BOX_MARGIN_PX,
) -> tuple[int, int, int, int]:
    left, top, right, bottom = box
    return (
        max(0, left - margin),
        max(0, top - margin),
        min(frame_width - 1, right + margin),
        min(frame_height - 1, bottom + margin),
    )


def detect_eclipse_circle(
    frame: bytes,
    header: SerHeader,
    box: Detection,
    previous: CircleDetection | None = None,
    *,
    previous_box: Detection | None = None,
    size_change_percent: float = 15.0,
) -> _CircleAttempt:
    """Fit the circular limb of a partially eclipsed bright object."""
    if not np.isfinite(size_change_percent) or not 0 <= size_change_percent < 100:
        raise ValueError("Size change percent must be at least 0 and less than 100")
    gray = _gray8(frame, header)
    if gray.max() <= 0:
        return _CircleAttempt(reason="frame has no nonzero pixels")

    left = int(round(box.x - box.width / 2.0))
    top = int(round(box.y - box.height / 2.0))
    box_width = int(round(box.width))
    box_height = int(round(box.height))
    if box_width < 1 or box_height < 1:
        return _CircleAttempt(reason="detected box is empty")
    frame_height, frame_width = gray.shape
    if (
        left < 0
        or top < 0
        or left + box_width > frame_width
        or top + box_height > frame_height
    ):
        return _CircleAttempt(reason="detected box is outside the frame")

    box_bounds = (left, top, left + box_width - 1, top + box_height - 1)
    evidence_bounds = _expand_box_bounds(box_bounds, frame_width, frame_height)
    box_pixels = gray[top : top + box_height, left : left + box_width]
    brightness_reference = float(
        np.percentile(box_pixels, _ECLIPSE_EDGE_BRIGHTNESS_PERCENTILE)
    )
    if brightness_reference <= 0.0:
        return _CircleAttempt(reason="detected box has no bright pixels")
    min_inside = _ECLIPSE_EDGE_MIN_BRIGHTNESS_RATIO * brightness_reference
    box_center = (box.x, box.y)
    box_size = float(max(box_width, box_height))
    default_min = 0.9 * min(box_width, box_height) / 2.0
    default_max = box_size
    wide_min = max(2.0, default_min * 0.5)
    wide_max = max(default_max * 1.5, wide_min + 2.0)

    centers, expected_radius = _eclipse_center_candidates(
        box, previous, previous_box
    )
    radius_prior = expected_radius
    hypotheses: list[_CenterHypothesis] = []
    for center in centers:
        angles, span_degrees = _angular_samples(
            center, evidence_bounds, _ECLIPSE_COARSE_ANGLES
        )
        if len(angles) < 6 or span_degrees <= 0.0:
            continue
        if span_degrees >= 360.0 - 1e-9:
            angle_step = 360.0 / len(angles)
        else:
            angle_step = span_degrees / max(1, len(angles) - 1)
        minimum_coverage = max(0.0, _ECLIPSE_MIN_ARC_DEGREES - angle_step)
        edges = _local_contrast_edges(
            gray,
            center,
            evidence_bounds,
            wide_min,
            wide_max,
            min_inside=min_inside,
            angles=angles,
            radius_step=_ECLIPSE_COARSE_RADIUS_STEP,
        )
        if edges is None:
            continue
        hypothesis = _radius_cluster(
            edges.points,
            edges.contrasts,
            center,
            minimum_coverage,
            radius_prior,
        )
        if hypothesis is not None:
            hypotheses.append(hypothesis)

    hypotheses.sort(key=lambda hypothesis: hypothesis.score, reverse=True)
    top_hypotheses = hypotheses[:2]
    candidates: list[_CircleCandidate] = []
    for hypothesis in top_hypotheses:
        band = max(
            _ECLIPSE_SEARCH_BAND_MIN_PX,
            2.0 * hypothesis.spread,
            _ECLIPSE_SEARCH_BAND_PERCENT / 100.0 * hypothesis.radius,
        )
        for factor in (1.0, 2.0):
            radius_min = max(2.0, hypothesis.radius - band * factor)
            radius_max = hypothesis.radius + band * factor
            candidate = _circle_candidate_from_edges(
                gray,
                hypothesis.center,
                evidence_bounds,
                box_center,
                box_size,
                radius_min,
                radius_max,
                min_inside=min_inside,
            )
            if candidate is not None:
                candidates.append(candidate)
                break

    if not candidates:
        for center in centers[:3]:
            candidate = _circle_candidate_from_edges(
                gray,
                center,
                evidence_bounds,
                box_center,
                box_size,
                wide_min,
                wide_max,
                min_inside=min_inside,
            )
            if candidate is not None:
                candidates.append(candidate)

    best = _select_circle_candidate(
        candidates, previous, size_change_percent, radius_prior
    )
    if best is None:
        return _CircleAttempt(reason="no circular limb was found in the detected box")
    best = _refine_selected_candidate(
        gray,
        best,
        evidence_bounds,
        box_center,
        box_size,
        min_inside=min_inside,
    )
    if best.inliers < max(6, int(0.2 * best.points)):
        return _CircleAttempt(reason="no circular limb was found in the detected box")
    return _circle_attempt_from_circle(best, previous, size_change_percent)


def _fill_eclipse_detections(
    detections: list[Detection | None],
    box_detections: list[Detection | None],
    attempts: list[_CircleAttempt | None],
    accepted_circles: list[CircleDetection | None],
) -> list[Detection | None]:
    first_circle = next(
        (circle for circle in accepted_circles if circle is not None),
        None,
    )
    if first_circle is None:
        return detections

    filled = list(detections)
    previous_circle: CircleDetection | None = None
    for index, detection in enumerate(detections):
        accepted = accepted_circles[index]
        if accepted is not None:
            previous_circle = accepted
            continue
        if detection is not None:
            continue
        base = previous_circle if previous_circle is not None else first_circle
        attempt = attempts[index] if index < len(attempts) else None
        box = box_detections[index] if index < len(box_detections) else None
        if (
            attempt is not None
            and (attempt.arc_rejected or attempt.arc_change_rejected)
            and attempt.fitted is not None
        ):
            fitted = attempt.fitted
            filled[index] = Detection(
                fitted.x,
                fitted.y,
                fitted.size,
                fitted.size,
                estimated=True,
            )
        elif box is not None and attempt is not None and attempt.radius_rejected:
            filled[index] = Detection(
                box.x,
                box.y,
                base.size,
                base.size,
                estimated=True,
            )
        else:
            filled[index] = Detection(
                base.x,
                base.y,
                base.size,
                base.size,
                estimated=True,
            )
    return filled


def _apply_eclipse_circles(
    frame_factory: Callable[[], Iterable[bytes]],
    header: SerHeader,
    detections: list[Detection | None],
    *,
    frame_count: int | None,
    size_change_percent: float,
    keep_all: bool,
    frame_label: str,
    progress_label: str,
    eclipse_diagnostics: list[EclipseFrameDiagnostic] | None = None,
) -> list[Detection | None]:
    box_detections = list(detections)
    results: list[Detection | None] = [None] * len(box_detections)
    attempts: list[_CircleAttempt | None] = [None] * len(box_detections)
    accepted_circles: list[CircleDetection | None] = [None] * len(box_detections)
    accepted_attempts: list[_CircleAttempt | None] = [None] * len(box_detections)
    previous: CircleDetection | None = None
    previous_box: Detection | None = None
    pending: CircleDetection | None = None
    pending_attempt: _CircleAttempt | None = None
    label = f"{frame_label} " if frame_label else ""
    action = "Keeping" if keep_all else "Dropping"

    frame_source = frame_factory()
    try:
        with tqdm(
            frame_source,
            total=frame_count,
            desc=f"{progress_label} (circle detection)",
            unit="frame",
        ) as frames:
            for index, frame in enumerate(frames):
                box = box_detections[index] if index < len(box_detections) else None
                if box is None:
                    continue
                attempt = detect_eclipse_circle(
                    frame,
                    header,
                    box,
                    previous,
                    previous_box=previous_box,
                    size_change_percent=size_change_percent,
                )
                attempts[index] = attempt
                circle = attempt.circle
                accepted_attempt: _CircleAttempt | None = None
                if (
                    circle is None
                    and previous is not None
                    and attempt.radius_rejected
                    and attempt.fitted is not None
                    and attempt.fitted.arc_degrees >= _ECLIPSE_MIN_ARC_DEGREES
                ):
                    fitted = attempt.fitted
                    if pending is not None:
                        allowed_arc_change = (
                            pending.arc_degrees * size_change_percent / 100.0
                        )
                        radius_close = (
                            abs(fitted.radius - pending.radius)
                            <= pending.radius
                            * _ECLIPSE_RADIUS_CHANGE_PERCENT
                            / 100.0
                        )
                        arc_close = (
                            abs(fitted.arc_degrees - pending.arc_degrees)
                            <= allowed_arc_change
                        )
                        if radius_close and arc_close:
                            circle = fitted
                            accepted_attempt = pending_attempt
                            pending = None
                            pending_attempt = None
                        else:
                            pending = fitted
                            pending_attempt = attempt
                    else:
                        pending = fitted
                        pending_attempt = attempt
                elif not (
                    attempt.radius_rejected
                    and attempt.fitted is not None
                    and attempt.fitted.arc_degrees >= _ECLIPSE_MIN_ARC_DEGREES
                ):
                    pending = None
                    pending_attempt = None

                if circle is not None:
                    accepted_circles[index] = circle
                    accepted_attempts[index] = accepted_attempt or attempt
                    previous = circle
                    previous_box = box
                    pending = None
                    pending_attempt = None
                    continue
                if previous is None:
                    reason = attempt.reason or "no circular limb was found"
                    raise ValueError(
                        "No circle detected in the first "
                        f"{label}frame with a detected target "
                        f"(frame {index + 1}): {reason}"
                    )
                reason = attempt.reason or "no circular limb was found"
                with tqdm.external_write_mode():
                    logger.warning(
                        "%s %sframe %d: %s",
                        action,
                        label,
                        index + 1,
                        reason,
                    )
    finally:
        close = getattr(frame_source, "close", None)
        if close is not None:
            close()

    results = [
        Detection(circle.x, circle.y, circle.size, circle.size)
        if circle is not None
        else None
        for circle in accepted_circles
    ]
    if keep_all:
        results = _fill_eclipse_detections(
            results,
            box_detections,
            attempts,
            accepted_circles,
        )
    if eclipse_diagnostics is not None:
        eclipse_diagnostics.clear()
        for index, box in enumerate(box_detections):
            circle = accepted_circles[index]
            attempt = accepted_attempts[index]
            if circle is not None:
                eclipse_diagnostics.append(
                    EclipseFrameDiagnostic(
                        index,
                        "accepted",
                        circle.radius,
                        circle.arc_degrees,
                        attempt.contrast if attempt is not None else None,
                        attempt.residual if attempt is not None else None,
                        attempt.inliers if attempt is not None else None,
                        attempt.points if attempt is not None else None,
                    )
                )
                continue
            if results[index] is not None:
                eclipse_diagnostics.append(
                    EclipseFrameDiagnostic(index, "estimated")
                )
                continue
            failed = attempts[index]
            fitted = failed.fitted if failed is not None else None
            eclipse_diagnostics.append(
                EclipseFrameDiagnostic(
                    index,
                    "no-box" if box is None else "rejected",
                    fitted.radius if fitted is not None else None,
                    fitted.arc_degrees if fitted is not None else None,
                    failed.contrast if failed is not None else None,
                    failed.residual if failed is not None else None,
                    failed.inliers if failed is not None else None,
                    failed.points if failed is not None else None,
                )
            )
    return results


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
    eclipse: bool = False,
    frame_label: str = "",
    progress_label: str = "Detecting target",
    eclipse_diagnostics: list[EclipseFrameDiagnostic] | None = None,
) -> tuple[list[Detection | None], list[bool]]:
    """Detect bright objects in every frame of a file."""
    if not np.isfinite(blackpoint_percent) or not 0 < blackpoint_percent < 100:
        raise ValueError("Blackpoint percent must be greater than 0 and less than 100")
    if not np.isfinite(size_change_percent) or not 0 <= size_change_percent < 100:
        raise ValueError("Size change percent must be at least 0 and less than 100")
    if eclipse_diagnostics is not None:
        eclipse_diagnostics.clear()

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
    if eclipse and any(detection is not None for detection in detections):
        detections = _apply_eclipse_circles(
            frame_factory,
            header,
            detections,
            frame_count=frame_count,
            size_change_percent=size_change_percent,
            keep_all=keep_all,
            frame_label=frame_label,
            progress_label=progress_label,
            eclipse_diagnostics=eclipse_diagnostics,
        )
    elif keep_all:
        detections = _fill_rejected_detections(detections, attempts, clipped_frames)
    return detections, clipped_frames
