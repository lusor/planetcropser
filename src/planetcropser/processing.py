"""Two-pass SER detection and lossless-resolution crop writing."""

from __future__ import annotations

import math
import logging
import os
from pathlib import Path
import tempfile
from typing import Literal

import numpy as np
from tqdm import tqdm

from .detection import Disk, detect_file_frames, fill_missing_disks
from .ser import (
    HEADER_SIZE,
    SerHeader,
    decode_frame,
    encode_header,
    iter_frame_bytes,
    parse_header,
    swap_pixel_endianness,
)

logger = logging.getLogger(__name__)


def _crop(frame: bytes, header: SerHeader, center: Disk, size: int | tuple[int, int]) -> bytes:
    image = decode_frame(frame, header)
    return _crop_array(image, center, size, header.color_id in (8, 9, 10, 11)).tobytes()


def _crop_array(
    image: np.ndarray,
    center: Disk,
    size: int | tuple[int, int],
    align_to_even: bool = False,
) -> np.ndarray:
    crop_width, crop_height = (size, size) if isinstance(size, int) else size
    x0 = int(round(center.x - crop_width / 2))
    y0 = int(round(center.y - crop_height / 2))
    if align_to_even:
        x0 -= x0 % 2
        y0 -= y0 % 2
    shape = (crop_height, crop_width) + image.shape[2:]
    cropped = np.zeros(shape, dtype=image.dtype)
    height, width = image.shape[:2]
    source_x0 = max(0, x0)
    source_y0 = max(0, y0)
    source_x1 = min(width, x0 + crop_width)
    source_y1 = min(height, y0 + crop_height)
    target_x0 = source_x0 - x0
    target_y0 = source_y0 - y0
    cropped[
        target_y0 : target_y0 + source_y1 - source_y0,
        target_x0 : target_x0 + source_x1 - source_x0,
    ] = image[source_y0:source_y1, source_x0:source_x1]
    return cropped


def _smooth(disks: list[Disk], window_size: int = 7) -> list[Disk]:
    half = window_size // 2
    result = []
    for index in range(len(disks)):
        window = disks[max(0, index - half) : index + half + 1]
        result.append(
            Disk(
                float(np.median([item.x for item in window])),
                float(np.median([item.y for item in window])),
                float(np.median([item.radius for item in window])),
                (
                    float(np.median([item.crop_radius for item in window if item.extent is not None]))
                    if any(item.extent is not None for item in window)
                    else None
                ),
                box_width=(
                    float(np.median([item.box_width for item in window if item.box_width is not None]))
                    if any(item.box_width is not None for item in window)
                    else None
                ),
                box_height=(
                    float(np.median([item.box_height for item in window if item.box_height is not None]))
                    if any(item.box_height is not None for item in window)
                    else None
                ),
            )
        )
    return result


def crop_ser_file(
    source: str | Path,
    destination: str | Path,
    *,
    margin: float = 0.5,
    min_radius: int = 2,
    max_radius: int | None = None,
    strategy: Literal["blackpoint", "box", "bright", "circle"] = "blackpoint",
    blackpoint_percent: float = 10.0,
    swap_endianness: bool = False,
) -> tuple[int, int]:
    source_path = Path(source)
    destination_path = Path(destination)
    if source_path.resolve() == destination_path.resolve():
        raise ValueError("Input and output paths must be different")
    if margin < 0:
        raise ValueError("Margin must be non-negative")
    if min_radius < 2 or (max_radius is not None and max_radius < min_radius):
        raise ValueError("Radius limits must satisfy 2 <= min_radius <= max_radius")
    if not np.isfinite(blackpoint_percent) or not 0 < blackpoint_percent < 100:
        raise ValueError("Blackpoint percent must be greater than 0 and less than 100")

    with source_path.open("rb") as input_file:
        header = parse_header(input_file.read(HEADER_SIZE))
        if swap_endianness:
            if header.bytes_per_sample == 1:
                raise ValueError("--swap-endianness requires 16-bit SER pixels")
            header = swap_pixel_endianness(header)

        def frame_factory():
            input_file.seek(HEADER_SIZE)
            yield from iter_frame_bytes(input_file, header)

        disks, clipped_frames, strategy = detect_file_frames(
            frame_factory,
            header,
            frame_count=header.frame_count,
            min_radius=min_radius,
            max_radius=max_radius,
            strategy=strategy,
            blackpoint_percent=blackpoint_percent,
            frame_label="SER",
        )
        logger.info("Using %s strategy for %s", strategy, source_path.name)
        trailing = input_file.read()
        tracked = _smooth(fill_missing_disks(disks))

    retained_indices = [index for index, disk in enumerate(disks) if disk is not None]
    if not retained_indices:
        raise ValueError("No planetary disk detected in any frame")
    trailing = _filter_frame_timestamps(trailing, header.frame_count, retained_indices)

    crop_width = int(
        math.ceil(max(disks[index].crop_width for index in retained_indices) * (1 + margin))
    )
    crop_height = int(
        math.ceil(max(disks[index].crop_height for index in retained_indices) * (1 + margin))
    )
    crop_width = max(2, crop_width)
    crop_height = max(2, crop_height)
    if header.color_id in (8, 9, 10, 11):
        crop_width += crop_width % 2
        crop_height += crop_height % 2
    crop_size = (crop_width, crop_height)
    output_header = encode_header(header, crop_width, crop_height, len(retained_indices))
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=destination_path.parent, prefix=f".{destination_path.name}.", delete=False
        ) as output_file:
            temporary_path = Path(output_file.name)
            output_file.write(output_header)
            with source_path.open("rb") as input_file:
                input_file.seek(HEADER_SIZE)
                with tqdm(
                    total=header.frame_count,
                    desc="Writing SER",
                    unit="frame",
                ) as progress:
                    for index, (frame, disk) in enumerate(
                        zip(iter_frame_bytes(input_file, header), tracked)
                    ):
                        if disks[index] is not None:
                            output_file.write(_crop(frame, header, tracked[index], crop_size))
                        progress.update(1)
                output_file.write(trailing)
        os.replace(temporary_path, destination_path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    return crop_size


def _filter_frame_timestamps(
    trailing: bytes,
    source_frame_count: int,
    retained_indices: list[int],
) -> bytes:
    if len(retained_indices) == source_frame_count:
        return trailing
    timestamp_size = source_frame_count * 8
    if len(trailing) < timestamp_size:
        return trailing
    prefix = trailing[:-timestamp_size]
    timestamps = trailing[-timestamp_size:]
    retained_timestamps = b"".join(
        timestamps[index * 8 : (index + 1) * 8] for index in retained_indices
    )
    return prefix + retained_timestamps
