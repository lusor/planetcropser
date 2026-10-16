"""Decode supported video files and write cropped frames to SER."""

from __future__ import annotations

import math
import logging
import os
from pathlib import Path
import struct
import tempfile

import cv2
import numpy as np
from tqdm import tqdm

from .detection import Disk, detect_disk, fill_missing_disks, is_fully_inside_frame
from .processing import _crop_array, _log_warning, _smooth
from .ser import SerHeader, create_ser_header

logger = logging.getLogger(__name__)


def _capture(path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Could not decode video input: {path}")
    return capture


def _frame_layout(frame: np.ndarray) -> tuple[int, int, int]:
    if frame.dtype != np.uint8:
        raise ValueError("Video frames must decode to 8-bit pixels")
    if frame.ndim == 2:
        return frame.shape[1], frame.shape[0], 0
    if frame.ndim == 3 and frame.shape[2] == 3:
        return frame.shape[1], frame.shape[0], 101
    raise ValueError(f"Unsupported decoded video frame shape: {frame.shape}")


def _validate_options(
    margin: float,
    min_radius: int,
    max_radius: int | None,
) -> None:
    if margin < 0:
        raise ValueError("Margin must be non-negative")
    if min_radius < 2 or (max_radius is not None and max_radius < min_radius):
        raise ValueError("Radius limits must satisfy 2 <= min_radius <= max_radius")


def crop_video_file(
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
    if destination_path.suffix.lower() != ".ser":
        raise ValueError("Output file must use the .ser extension")
    _validate_options(margin, min_radius, max_radius)

    capture = _capture(source_path)
    fps = capture.get(cv2.CAP_PROP_FPS)
    estimated_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if estimated_frame_count <= 0:
        estimated_frame_count = None
    if not math.isfinite(fps) or fps <= 0:
        fps = 25.0
    disks: list[Disk | None] = []
    previous = None
    input_header: SerHeader | None = None
    frame_count = 0
    try:
        with tqdm(
            total=estimated_frame_count,
            desc="Detecting target",
            unit="frame",
        ) as progress:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                width, height, color_id = _frame_layout(frame)
                if input_header is None:
                    input_header = create_ser_header(width, height, 1, color_id)
                elif (width, height, color_id) != (
                    input_header.width,
                    input_header.height,
                    input_header.color_id,
                ):
                    raise ValueError("Video frame dimensions or color format changed during decoding")
                frame_count += 1

                found = detect_disk(frame.tobytes(), input_header, previous, min_radius, max_radius)
                clipped = found is not None and not is_fully_inside_frame(found, width, height)
                if clipped:
                    _log_warning(
                        logger,
                        "Dropping video frame %d: planet or rings are clipped by the frame edge",
                        frame_count,
                    )
                    found = None
                disks.append(found)
                if found is not None:
                    previous = found
                elif not clipped:
                    _log_warning(
                        logger,
                        "Dropping video frame %d: target was not recognized",
                        frame_count,
                    )
                progress.update(1)
            progress.total = frame_count
            progress.refresh()
    finally:
        capture.release()

    if input_header is None:
        raise ValueError("Video contains no decodable frames")
    tracked = _smooth(fill_missing_disks(disks))
    retained_indices = [index for index, disk in enumerate(disks) if disk is not None]
    output_frame_count = len(retained_indices)

    crop_size = int(
        math.ceil(max(tracked[index].crop_radius for index in retained_indices) * 2 * (1 + margin))
    )
    crop_size = max(2, crop_size)
    if input_header.color_id in (8, 9, 10, 11) and crop_size % 2:
        crop_size += 1
    output_header = create_ser_header(
        crop_size,
        crop_size,
        output_frame_count,
        input_header.color_id,
    )
    start_ticks = struct.unpack_from("<Q", output_header.raw, 170)[0]
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        capture = _capture(source_path)
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=destination_path.parent, prefix=f".{destination_path.name}.", delete=False
            ) as output_file:
                temporary_path = Path(output_file.name)
                output_file.write(output_header.raw)
                source_index = 0
                with tqdm(total=frame_count, desc="Writing SER", unit="frame") as progress:
                    while True:
                        ok, frame = capture.read()
                        if not ok:
                            break
                        if source_index >= frame_count:
                            raise ValueError("Video frame count changed between processing passes")
                        width, height, color_id = _frame_layout(frame)
                        if (width, height, color_id) != (
                            input_header.width,
                            input_header.height,
                            input_header.color_id,
                        ):
                            raise ValueError("Video frame dimensions or color format changed during decoding")
                        if disks[source_index] is not None:
                            cropped = _crop_array(frame, tracked[source_index], crop_size)
                            output_file.write(cropped.tobytes())
                        source_index += 1
                        progress.update(1)
                if source_index != frame_count:
                    raise ValueError("Video frame count changed between processing passes")
                for index in retained_indices:
                    timestamp = start_ticks + round(index * 10_000_000 / fps)
                    output_file.write(struct.pack("<Q", timestamp))
        finally:
            capture.release()
        os.replace(temporary_path, destination_path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    return crop_size, crop_size