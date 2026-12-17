"""Global white-balance and stretch adjustment for cropped frames."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .detection import BAYER_IDS

logger = logging.getLogger(__name__)

WHITE_BALANCE_MODES = frozenset({"none", "gray-world", "white-patch"})
_COMPUTED_WHITE_BALANCE_MODES = frozenset({"gray-world", "white-patch"})
MAX_WHITE_BALANCE_GAIN = 65535.0

_BAYER_CHANNELS = {
    8: ((2, 1), (1, 0)),
    9: ((1, 2), (0, 1)),
    10: ((1, 0), (2, 1)),
    11: ((0, 1), (1, 2)),
}


@dataclass(frozen=True)
class RawAdjustment:
    gains: tuple[float, float, float]
    scale: float


def normalize_white_balance(
    value: str | tuple[float, float, float] | None,
) -> str | tuple[float, float, float] | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in WHITE_BALANCE_MODES:
            return text
        parts: list[str] = text.split(",")
    else:
        parts = [str(part) for part in value]
    if len(parts) != 3:
        raise ValueError(
            "White balance must be none, gray-world, white-patch, or R,G,B"
        )
    try:
        gains = tuple(float(part) for part in parts)
    except ValueError as exc:
        raise ValueError(
            "White balance must be none, gray-world, white-patch, or R,G,B"
        ) from exc
    if any(
        not math.isfinite(gain)
        or gain < 0
        or gain > MAX_WHITE_BALANCE_GAIN
        for gain in gains
    ):
        raise ValueError(
            "White-balance multipliers must be between 0 and "
            f"{MAX_WHITE_BALANCE_GAIN:g}"
        )
    if not any(gain > 0 for gain in gains):
        raise ValueError("At least one white-balance multiplier must be positive")
    return (gains[0], gains[1], gains[2])


def validate_stretch_percent(value: float) -> None:
    if not math.isfinite(value) or not 0 < value <= 100:
        raise ValueError("Stretch percent must be greater than 0 and at most 100")


def white_balance_mode(
    color_id: int,
    white_balance: str | tuple[float, float, float] | None,
    *,
    bayer_default: str = "none",
) -> str | tuple[float, float, float]:
    if isinstance(white_balance, tuple):
        if color_id == 0:
            raise ValueError(
                "Explicit white-balance gains are not supported for mono input"
            )
        return white_balance
    if color_id == 0:
        return "none"
    if white_balance is None:
        return bayer_default if color_id in BAYER_IDS else "none"
    return white_balance


def resolve_adjustment(
    color_id: int,
    stretch_percent: float | None,
    white_balance: str | tuple[float, float, float] | None,
    *,
    bayer_default: str = "none",
) -> tuple[str | tuple[float, float, float], float | None]:
    if stretch_percent is not None:
        validate_stretch_percent(stretch_percent)
    normalized = normalize_white_balance(white_balance)
    mode = white_balance_mode(color_id, normalized, bayer_default=bayer_default)
    if stretch_percent is None:
        if mode == "none":
            return mode, None
        return mode, 100.0
    return mode, stretch_percent


def _channel_indices(color_id: int, shape: tuple[int, int]) -> np.ndarray:
    pattern = _BAYER_CHANNELS[color_id]
    indices = np.empty(shape, dtype=np.uint8)
    for row in range(2):
        for column in range(2):
            indices[row::2, column::2] = pattern[row][column]
    return indices


def _accumulate(
    image: np.ndarray,
    color_id: int,
    sums: np.ndarray,
    maxima: np.ndarray,
    counts: np.ndarray,
) -> None:
    if color_id == 0:
        values = image.astype(np.float64, copy=False)
        sums[0] += values.sum(dtype=np.float64)
        maxima[0] = max(maxima[0], float(values.max()))
        counts[0] += values.size
        return
    if color_id in BAYER_IDS:
        indices = _channel_indices(color_id, image.shape)
        values = image.astype(np.float64, copy=False)
        for channel in range(3):
            samples = values[indices == channel]
            if samples.size:
                sums[channel] += samples.sum(dtype=np.float64)
                maxima[channel] = max(maxima[channel], float(samples.max()))
                counts[channel] += samples.size
        return
    values = image.astype(np.float64, copy=False)
    if color_id == 100:
        channels = (values[..., 0], values[..., 1], values[..., 2])
    else:
        channels = (values[..., 2], values[..., 1], values[..., 0])
    for channel, samples in enumerate(channels):
        sums[channel] += samples.sum(dtype=np.float64)
        maxima[channel] = max(maxima[channel], float(samples.max()))
        counts[channel] += samples.size


def _gains_and_scale(
    mode: str | tuple[float, float, float],
    stretch_percent: float,
    sums: np.ndarray,
    maxima: np.ndarray,
    counts: np.ndarray,
    max_value: float,
) -> RawAdjustment:
    if mode == "gray-world":
        means = np.divide(
            sums,
            counts,
            out=np.zeros(3, dtype=np.float64),
            where=counts > 0,
        )
        mean_all = float(means.mean())
        gains = tuple(
            mean_all / float(mean) if mean > 0 else 1.0 for mean in means
        )
    elif mode == "white-patch":
        mean_max = float(maxima.mean())
        gains = tuple(
            mean_max / float(maximum) if maximum > 0 else 1.0
            for maximum in maxima
        )
    elif mode == "none":
        gains = (1.0, 1.0, 1.0)
    else:
        gains = tuple(float(gain) for gain in mode)

    global_max = max(float(maxima[index]) * gains[index] for index in range(3))
    if global_max <= 0:
        raise ValueError("Frames contain no brightness")
    scale = (stretch_percent / 100.0 * max_value) / global_max
    return RawAdjustment(gains, scale)


def compute_raw_adjustment(
    frames: Iterable[np.ndarray],
    color_id: int,
    mode: str | tuple[float, float, float],
    stretch_percent: float,
    max_value: float,
) -> RawAdjustment:
    sums = np.zeros(3, dtype=np.float64)
    maxima = np.zeros(3, dtype=np.float64)
    counts = np.zeros(3, dtype=np.int64)
    for image in frames:
        _accumulate(image, color_id, sums, maxima, counts)
    if not counts.any():
        raise ValueError("No frames are available")
    if color_id == 0:
        mode = "none"
    adjustment = _gains_and_scale(
        mode,
        stretch_percent,
        sums,
        maxima,
        counts,
        max_value,
    )
    log_computed_white_balance(mode, adjustment.gains)
    return adjustment


def log_computed_white_balance(
    mode: str | tuple[float, float, float],
    gains: tuple[float, float, float],
) -> None:
    """Report computed channel gains as normalized, display-only multipliers."""
    if mode not in _COMPUTED_WHITE_BALANCE_MODES:
        return
    minimum = min(gains)
    if minimum <= 0.0:
        return
    normalized = tuple(
        f"{gain / minimum:.2f}".rstrip("0").rstrip(".") for gain in gains
    )
    if all(value == "1" for value in normalized):
        return
    logger.info(
        "White balance %s gains (R,G,B): %s (reuse: --white-balance %s)",
        mode,
        ", ".join(normalized),
        ",".join(normalized),
    )


def apply_raw_adjustment(
    image: np.ndarray,
    color_id: int,
    adjustment: RawAdjustment,
    max_value: float,
) -> np.ndarray:
    gains, scale = adjustment.gains, adjustment.scale
    if color_id == 0:
        adjusted = image.astype(np.float64, copy=False) * scale
    elif color_id in BAYER_IDS:
        indices = _channel_indices(color_id, image.shape)
        gain_map = np.asarray(gains, dtype=np.float64)[indices]
        adjusted = image.astype(np.float64, copy=False) * gain_map * scale
    else:
        values = image.astype(np.float64, copy=False)
        if color_id == 100:
            rgb = values
        else:
            rgb = values[..., ::-1]
        rgb = rgb * np.asarray(gains, dtype=np.float64) * scale
        adjusted = rgb if color_id == 100 else rgb[..., ::-1]
    adjusted = np.clip(np.rint(adjusted), 0, max_value)
    return adjusted.astype(image.dtype)
