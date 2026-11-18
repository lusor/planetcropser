"""Animated GIF export from cropped SER and video frames."""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator

import cv2
import numpy as np
from PIL import Image

from .detection import BAYER_CODES, BAYER_IDS, Detection
from .eclipse_stats import EclipseFrameDiagnostic
from .processing import (
    _crop_array,
    _crop_size,
    _detect_frames,
    _retained_and_valid_indices,
    _validate_options,
    _validate_paths,
)
from .ser import (
    HEADER_SIZE,
    SerHeader,
    create_ser_header,
    decode_frame,
    file_size_error,
    iter_frame_bytes,
    parse_header,
    swap_pixel_endianness,
)
from .video import _capture, _frame_layout

_WHITE_BALANCE_MODES = {"none", "gray-world", "white-patch"}


@dataclass(frozen=True)
class GifResult:
    width: int
    height: int
    source_frame_count: int
    output_frame_count: int
    eclipse_frames: tuple[EclipseFrameDiagnostic, ...] | None = None


def _validate_gif_options(
    duration: float,
    fps: float,
    stretch_percent: float,
) -> None:
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("GIF duration must be greater than 0")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("GIF frame rate must be greater than 0")
    if not math.isfinite(stretch_percent) or not 0 < stretch_percent <= 100:
        raise ValueError("GIF stretch percent must be greater than 0 and at most 100")


def _normalize_white_balance(
    value: str | tuple[float, float, float] | None,
) -> str | tuple[float, float, float] | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _WHITE_BALANCE_MODES:
            return text
        parts: list[str] = text.split(",")
    else:
        parts = [str(part) for part in value]
    if len(parts) != 3:
        raise ValueError(
            "GIF white balance must be none, gray-world, white-patch, or R,G,B"
        )
    try:
        gains = tuple(float(part) for part in parts)
    except ValueError as exc:
        raise ValueError(
            "GIF white balance must be none, gray-world, white-patch, or R,G,B"
        ) from exc
    if any(not math.isfinite(gain) or gain <= 0 for gain in gains):
        raise ValueError("GIF white-balance multipliers must be positive")
    return (gains[0], gains[1], gains[2])


def _select_frame_indices(indices: list[int], count: int) -> list[int]:
    if not indices:
        raise ValueError("No frames are available for GIF output")
    if count >= len(indices):
        return list(indices)
    if count <= 1:
        return [indices[0]]
    positions = np.linspace(0, len(indices) - 1, count)
    return [indices[int(round(float(position)))] for position in positions]


def _to_rgb_float(image: np.ndarray, color_id: int, bayer: bool) -> np.ndarray:
    if bayer:
        bgr = cv2.cvtColor(image, BAYER_CODES[color_id])
        return bgr[..., ::-1].astype(np.float32, copy=False)
    if image.ndim == 2:
        rgb = np.repeat(image[..., None], 3, axis=2)
    elif color_id == 100:
        rgb = image
    else:
        rgb = image[..., ::-1]
    return rgb.astype(np.float32, copy=False)


def _white_balance_mode(
    color_id: int,
    white_balance: str | tuple[float, float, float] | None,
) -> str | tuple[float, float, float]:
    if color_id in BAYER_IDS:
        return "gray-world" if white_balance is None else white_balance
    if isinstance(white_balance, tuple):
        if color_id == 0:
            raise ValueError(
                "Explicit GIF white-balance gains are not supported for mono input"
            )
        return white_balance
    if color_id == 0:
        return "none"
    return "none" if white_balance is None else white_balance


def _gains_and_scale(
    frames: Callable[[], Iterable[tuple[int, np.ndarray]]],
    color_id: int,
    bayer: bool,
    white_balance: str | tuple[float, float, float],
    stretch_percent: float,
) -> tuple[tuple[float, float, float], float]:
    sums = np.zeros(3, dtype=np.float64)
    maxima = np.zeros(3, dtype=np.float32)
    pixels = 0
    for _index, image in frames():
        rgb = _to_rgb_float(image, color_id, bayer)
        if white_balance == "gray-world":
            sums += rgb.sum(axis=(0, 1), dtype=np.float64)
        maxima = np.maximum(maxima, rgb.max(axis=(0, 1)))
        pixels += rgb.shape[0] * rgb.shape[1]
    if not pixels:
        raise ValueError("No frames are available for GIF output")

    if white_balance == "gray-world":
        means = sums / pixels
        mean_all = float(means.mean())
        gains = tuple(
            mean_all / float(mean) if mean > 0 else 1.0 for mean in means
        )
    elif white_balance == "white-patch":
        mean_max = float(maxima.mean())
        gains = tuple(
            mean_max / float(maximum) if maximum > 0 else 1.0
            for maximum in maxima
        )
    elif white_balance == "none":
        gains = (1.0, 1.0, 1.0)
    else:
        gains = tuple(float(gain) for gain in white_balance)

    global_max = max(float(maxima[index]) * gains[index] for index in range(3))
    if global_max <= 0:
        raise ValueError("Selected frames contain no brightness")
    scale = (stretch_percent / 100.0 * 255.0) / global_max
    return gains, scale


def _render_frame(
    image: np.ndarray,
    color_id: int,
    bayer: bool,
    gains: tuple[float, float, float],
    scale: float,
) -> Image.Image:
    rgb = _to_rgb_float(image, color_id, bayer)
    rgb *= np.asarray(gains, dtype=np.float32)
    rgb *= np.float32(scale)
    np.clip(rgb, 0, 255, out=rgb)
    return Image.fromarray(rgb.astype(np.uint8))


def _brightest_color(images: list[Image.Image]) -> tuple[int, int, int]:
    brightest = (0, 0, 0)
    highest = -1
    for image in images:
        pixels = np.asarray(image).reshape(-1, 3)
        scores = pixels.max(axis=1)
        index = int(np.argmax(scores))
        score = int(scores[index])
        if score > highest:
            highest = score
            brightest = tuple(int(channel) for channel in pixels[index])
    return brightest


def _global_palette(images: list[Image.Image]) -> Image.Image:
    total_pixels = sum(image.width * image.height for image in images)
    stride = max(1, total_pixels // 1_000_000)
    samples = []
    for image in images:
        pixels = np.asarray(image).reshape(-1, 3)
        samples.append(pixels[::stride])
        brightest = int(np.argmax(pixels.max(axis=1)))
        samples.append(pixels[brightest : brightest + 1])
    sample_pixels = np.concatenate(samples, axis=0)
    side = math.ceil(math.sqrt(len(sample_pixels)))
    padding = side * side - len(sample_pixels)
    if padding:
        sample_pixels = np.concatenate(
            [sample_pixels, np.repeat(sample_pixels[-1:], padding, axis=0)],
            axis=0,
        )
    sample = Image.fromarray(sample_pixels.reshape(side, side, 3))
    palette = sample.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    raw_palette = palette.getpalette()
    if len(raw_palette) < 768:
        raw_palette = raw_palette + [0] * (768 - len(raw_palette))
    entries = [
        tuple(raw_palette[index : index + 3])
        for index in range(0, 768, 3)
    ]
    brightest = _brightest_color(images)
    brightest_index = min(
        range(len(entries)),
        key=lambda index: sum(
            (entries[index][channel] - brightest[channel]) ** 2
            for channel in range(3)
        ),
    )
    raw_palette[brightest_index * 3 : brightest_index * 3 + 3] = list(brightest)
    palette.putpalette(raw_palette)
    return palette


def _palette_images(images: list[Image.Image]) -> list[Image.Image]:
    palette = _global_palette(images)
    return [
        image.quantize(palette=palette, dither=Image.Dither.NONE)
        for image in images
    ]


def _save_gif(
    images: list[Image.Image],
    source_path: Path,
    destination_path: Path,
    delay_cs: int,
) -> None:
    if not images:
        raise ValueError("No frames are available for GIF output")
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination_path.parent,
            prefix=f".{destination_path.name}.",
            suffix=".gif",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        images[0].save(
            temporary_path,
            format="GIF",
            save_all=True,
            append_images=images[1:],
            duration=delay_cs * 10,
            loop=0,
            optimize=False,
        )
        os.chmod(temporary_path, source_path.stat().st_mode)
        os.replace(temporary_path, destination_path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def _ser_frames(
    source_path: Path,
    header: SerHeader,
    disks: list[Detection | None],
    selected_indices: list[int],
    crop_size: tuple[int, int],
) -> Callable[[], Iterator[tuple[int, np.ndarray]]]:
    def frames():
        with source_path.open("rb") as source:
            for index in selected_indices:
                source.seek(HEADER_SIZE + index * header.frame_size)
                frame = source.read(header.frame_size)
                if len(frame) != header.frame_size:
                    raise ValueError(f"SER frame {index + 1} is truncated")
                image = decode_frame(frame, header)
                disk = disks[index]
                assert disk is not None
                yield index, _crop_array(
                    image,
                    disk,
                    crop_size,
                    header.color_id in BAYER_IDS,
                )

    return frames


def _video_frames(
    source_path: Path,
    header: SerHeader,
    disks: list[Detection | None],
    selected_indices: list[int],
    crop_size: tuple[int, int],
    frame_count: int,
) -> Callable[[], Iterator[tuple[int, np.ndarray]]]:
    selected = set(selected_indices)

    def frames():
        capture = _capture(source_path)
        try:
            source_index = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if source_index >= frame_count:
                    raise ValueError("Video frame count changed between processing passes")
                width, height, color_id = _frame_layout(frame)
                if (width, height, color_id) != (
                    header.width,
                    header.height,
                    header.color_id,
                ):
                    raise ValueError(
                        "Video frame dimensions or color format changed during decoding"
                    )
                if source_index in selected:
                    disk = disks[source_index]
                    assert disk is not None
                    yield source_index, _crop_array(frame, disk, crop_size)
                source_index += 1
            if source_index != frame_count:
                raise ValueError("Video frame count changed between processing passes")
        finally:
            capture.release()

    return frames


def _write_animations(
    frames: Callable[[], Iterable[tuple[int, np.ndarray]]],
    source_path: Path,
    destination_path: Path,
    crop_size: tuple[int, int],
    color_id: int,
    white_balance: str | tuple[float, float, float],
    stretch_percent: float,
    fps: float,
) -> None:
    bayer = color_id in BAYER_IDS
    gains, scale = _gains_and_scale(
        frames,
        color_id,
        bayer,
        white_balance,
        stretch_percent,
    )
    images = [
        _render_frame(image, color_id, bayer, gains, scale)
        for _index, image in frames()
    ]
    _save_gif(
        _palette_images(images),
        source_path,
        destination_path,
        max(1, round(100 / fps)),
    )


def _gif_ser_file(
    source_path: Path,
    destination_path: Path,
    *,
    duration: float,
    fps: float,
    stretch_percent: float,
    white_balance: str | tuple[float, float, float] | None,
    margin: float,
    min_size: int,
    max_size: int | None,
    blackpoint_percent: float,
    size_change_percent: float,
    keep_all: bool,
    swap_endianness: bool,
    square: bool,
    eclipse: bool,
) -> GifResult:
    with source_path.open("rb") as source:
        header = parse_header(source.read(HEADER_SIZE))
        size_error = file_size_error(header, os.fstat(source.fileno()).st_size)
        if size_error is not None:
            raise ValueError(size_error)
        if swap_endianness:
            if header.bytes_per_sample == 1:
                raise ValueError("--swap-endianness requires 16-bit SER pixels")
            header = swap_pixel_endianness(header)

        def frame_factory():
            source.seek(HEADER_SIZE)
            yield from iter_frame_bytes(source, header)

        eclipse_diagnostics = [] if eclipse else None
        disks = _detect_frames(
            frame_factory,
            header,
            frame_count=header.frame_count,
            min_size=min_size,
            max_size=max_size,
            blackpoint_percent=blackpoint_percent,
            size_change_percent=size_change_percent,
            keep_all=keep_all,
            eclipse=eclipse,
            frame_label="SER",
            eclipse_diagnostics=eclipse_diagnostics,
        )

    retained, valid = _retained_and_valid_indices(disks)
    selected = _select_frame_indices(
        retained,
        min(len(retained), max(1, round(duration * fps))),
    )
    crop_size = _crop_size(
        disks,
        valid,
        margin,
        square,
        align_to_even=header.color_id in BAYER_IDS,
    )
    white_balance_mode = _white_balance_mode(header.color_id, white_balance)
    _write_animations(
        _ser_frames(source_path, header, disks, selected, crop_size),
        source_path,
        destination_path,
        crop_size,
        header.color_id,
        white_balance_mode,
        stretch_percent,
        fps,
    )
    return GifResult(
        crop_size[0],
        crop_size[1],
        header.frame_count,
        len(selected),
        tuple(eclipse_diagnostics) if eclipse_diagnostics is not None else None,
    )


def _gif_video_file(
    source_path: Path,
    destination_path: Path,
    *,
    duration: float,
    fps: float,
    stretch_percent: float,
    white_balance: str | tuple[float, float, float] | None,
    margin: float,
    min_size: int,
    max_size: int | None,
    blackpoint_percent: float,
    size_change_percent: float,
    keep_all: bool,
    square: bool,
    eclipse: bool,
) -> GifResult:
    capture = _capture(source_path)
    frame_count_value = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    estimated_frame_count = (
        int(frame_count_value)
        if math.isfinite(frame_count_value) and frame_count_value > 0
        else None
    )
    try:
        ok, first_frame = capture.read()
        if not ok:
            raise ValueError("Video contains no decodable frames")
        width, height, color_id = _frame_layout(first_frame)
        header = create_ser_header(width, height, 1, color_id)
    finally:
        capture.release()

    def frame_factory():
        frame_capture = _capture(source_path)
        try:
            while True:
                ok, frame = frame_capture.read()
                if not ok:
                    break
                current_width, current_height, current_color_id = _frame_layout(frame)
                if (current_width, current_height, current_color_id) != (
                    header.width,
                    header.height,
                    header.color_id,
                ):
                    raise ValueError(
                        "Video frame dimensions or color format changed during decoding"
                    )
                yield frame.tobytes()
        finally:
            frame_capture.release()

    eclipse_diagnostics = [] if eclipse else None
    disks = _detect_frames(
        frame_factory,
        header,
        frame_count=estimated_frame_count,
        min_size=min_size,
        max_size=max_size,
        blackpoint_percent=blackpoint_percent,
        size_change_percent=size_change_percent,
        keep_all=keep_all,
        eclipse=eclipse,
        frame_label="video",
        eclipse_diagnostics=eclipse_diagnostics,
    )
    frame_count = len(disks)
    retained, valid = _retained_and_valid_indices(disks)
    selected = _select_frame_indices(
        retained,
        min(len(retained), max(1, round(duration * fps))),
    )
    crop_size = _crop_size(disks, valid, margin, square)
    white_balance_mode = _white_balance_mode(header.color_id, white_balance)
    _write_animations(
        _video_frames(
            source_path,
            header,
            disks,
            selected,
            crop_size,
            frame_count,
        ),
        source_path,
        destination_path,
        crop_size,
        header.color_id,
        white_balance_mode,
        stretch_percent,
        fps,
    )
    return GifResult(
        crop_size[0],
        crop_size[1],
        frame_count,
        len(selected),
        tuple(eclipse_diagnostics) if eclipse_diagnostics is not None else None,
    )


def create_gif(
    source: str | Path,
    destination: str | Path,
    *,
    duration: float = 10.0,
    fps: float = 10.0,
    stretch_percent: float = 100.0,
    white_balance: str | tuple[float, float, float] | None = None,
    margin: float = 0.5,
    min_size: int = 4,
    max_size: int | None = None,
    blackpoint_percent: float = 10.0,
    size_change_percent: float = 15.0,
    keep_all: bool = False,
    swap_endianness: bool = False,
    square: bool = False,
    eclipse: bool = False,
) -> GifResult:
    """Write an animated GIF from cropped SER or video frames."""
    source_path = Path(source)
    destination_path = Path(destination)
    if source_path.suffix.lower() == ".gif":
        raise ValueError("GIF input is not supported")
    if destination_path.suffix.lower() != ".gif":
        raise ValueError("GIF output must use the .gif extension")
    if not source_path.is_file():
        raise ValueError(f"Input file does not exist: {source_path}")
    _validate_paths(source_path, destination_path)
    _validate_options(
        margin,
        min_size,
        max_size,
        blackpoint_percent,
        size_change_percent,
        eclipse=eclipse,
        square=square,
    )
    _validate_gif_options(duration, fps, stretch_percent)
    normalized_white_balance = _normalize_white_balance(white_balance)
    if source_path.suffix.lower() == ".ser":
        return _gif_ser_file(
            source_path,
            destination_path,
            duration=duration,
            fps=fps,
            stretch_percent=stretch_percent,
            white_balance=normalized_white_balance,
            margin=margin,
            min_size=min_size,
            max_size=max_size,
            blackpoint_percent=blackpoint_percent,
            size_change_percent=size_change_percent,
            keep_all=keep_all,
            swap_endianness=swap_endianness,
            square=square,
            eclipse=eclipse,
        )
    if swap_endianness:
        raise ValueError("--swap-endianness can only be used with SER input")
    return _gif_video_file(
        source_path,
        destination_path,
        duration=duration,
        fps=fps,
        stretch_percent=stretch_percent,
        white_balance=normalized_white_balance,
        margin=margin,
        min_size=min_size,
        max_size=max_size,
        blackpoint_percent=blackpoint_percent,
        size_change_percent=size_change_percent,
        keep_all=keep_all,
        square=square,
        eclipse=eclipse,
    )
