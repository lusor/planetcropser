"""Two-pass SER detection and lossless-resolution crop writing."""

from __future__ import annotations

import math
import logging
import os
from pathlib import Path
import tempfile

import numpy as np
from tqdm import tqdm

from .detection import Disk, detect_disk, fill_missing_disks, is_fully_inside_frame
from .ser import HEADER_SIZE, SerHeader, decode_frame, encode_header, iter_frame_bytes, parse_header

logger = logging.getLogger(__name__)


def _log_warning(target_logger: logging.Logger, message: str, *args: object) -> None:
    with tqdm.external_write_mode():
        target_logger.warning(message, *args)


def _crop(frame: bytes, header: SerHeader, center: Disk, size: int) -> bytes:
    image = decode_frame(frame, header)
    return _crop_array(image, center, size, header.color_id in (8, 9, 10, 11)).tobytes()


def _crop_array(
    image: np.ndarray,
    center: Disk,
    size: int,
    align_to_even: bool = False,
) -> np.ndarray:
    x0 = int(round(center.x - size / 2))
    y0 = int(round(center.y - size / 2))
    if align_to_even:
        x0 -= x0 % 2
        y0 -= y0 % 2
    shape = (size, size) + image.shape[2:]
    cropped = np.zeros(shape, dtype=image.dtype)
    height, width = image.shape[:2]
    source_x0 = max(0, x0)
    source_y0 = max(0, y0)
    source_x1 = min(width, x0 + size)
    source_y1 = min(height, y0 + size)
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
            )
        )
    return result


def crop_ser_file(
    source: str | Path,
    destination: str | Path,
    *,
    margin: float = 1.0,
    min_radius: int = 2,
    max_radius: int | None = None,
) -> tuple[int, int]:
    source_path = Path(source)
    destination_path = Path(destination)
    if source_path.resolve() == destination_path.resolve():
        raise ValueError("Input and output paths must be different")
    if margin < 0:
        raise ValueError("Margin must be non-negative")
    if min_radius < 2 or (max_radius is not None and max_radius < min_radius):
        raise ValueError("Radius limits must satisfy 2 <= min_radius <= max_radius")

    with source_path.open("rb") as input_file:
        header = parse_header(input_file.read(HEADER_SIZE))
        disks: list[Disk | None] = []
        previous = None
        detection_frames = tqdm(
            iter_frame_bytes(input_file, header),
            total=header.frame_count,
            desc="Detecting target",
            unit="frame",
        )
        for frame_index, frame in enumerate(detection_frames):
            found = detect_disk(frame, header, previous, min_radius, max_radius)
            clipped = found is not None and not is_fully_inside_frame(
                found, header.width, header.height
            )
            if clipped:
                _log_warning(
                    logger,
                    "Dropping SER frame %d: planet or rings are clipped by the frame edge",
                    frame_index + 1,
                )
                found = None
            disks.append(found)
            if found is not None:
                previous = found
            elif not clipped:
                _log_warning(
                    logger,
                    "Dropping SER frame %d: target was not recognized",
                    frame_index + 1,
                )
        trailing = input_file.read()
        tracked = _smooth(fill_missing_disks(disks))

    retained_indices = [index for index, disk in enumerate(disks) if disk is not None]
    if not retained_indices:
        raise ValueError("No planetary disk detected in any frame")
    trailing = _filter_frame_timestamps(trailing, header.frame_count, retained_indices)

    crop_size = int(
        math.ceil(max(tracked[index].crop_radius for index in retained_indices) * 2 * (1 + margin))
    )
    crop_size = max(2, crop_size)
    if header.color_id in (8, 9, 10, 11) and crop_size % 2:
        crop_size += 1
    output_header = encode_header(header, crop_size, crop_size, len(retained_indices))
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
                            output_file.write(_crop(frame, header, disk, crop_size))
                        progress.update(1)
                output_file.write(trailing)
        os.replace(temporary_path, destination_path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    return crop_size, crop_size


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
