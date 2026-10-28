"""Decode supported video files and write cropped frames to SER or video."""

from __future__ import annotations

import math
import os
import struct
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .detection import Detection, detect_file_frames
from .processing import _crop_array
from .ser import SerHeader, create_ser_header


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
    min_size: int,
    max_size: int | None,
) -> None:
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("Margin must be non-negative")
    if min_size < 2 or (max_size is not None and max_size < min_size):
        raise ValueError("Size limits must satisfy 2 <= min_size <= max_size")


def _fourcc_string(value: float) -> str | None:
    if not math.isfinite(value) or value <= 0:
        return None
    codec = int(value)
    text = "".join(chr((codec >> (8 * index)) & 0xFF) for index in range(4))
    if text == "????" or not all(32 <= ord(char) <= 126 for char in text):
        return None
    return text


@contextmanager
def _quiet_stderr() -> Iterator[None]:
    sys.stderr.flush()
    try:
        saved_stderr = os.dup(2)
    except OSError:
        yield
        return
    try:
        null_fd = os.open(os.devnull, os.O_WRONLY)
    except OSError:
        os.close(saved_stderr)
        yield
        return
    try:
        os.dup2(null_fd, 2)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved_stderr, 2)
        os.close(null_fd)
        os.close(saved_stderr)


def _open_video_writer(
    destination: Path,
    fps: float,
    size: tuple[int, int],
    source_fourcc: str | None,
    is_color: bool,
) -> cv2.VideoWriter:
    codecs = []
    if source_fourcc is not None:
        codecs.append(source_fourcc)
    fallback = {
        ".avi": "MJPG",
        ".mp4": "mp4v",
        ".m4v": "mp4v",
        ".mov": "mp4v",
    }.get(destination.suffix.lower())
    if fallback is not None and all(
        codec.upper() != fallback.upper() for codec in codecs
    ):
        codecs.append(fallback)
    for codec in codecs:
        quiet = (
            codec == source_fourcc
            and fallback is not None
            and codec.upper() != fallback.upper()
        )
        with _quiet_stderr() if quiet else nullcontext():
            writer = cv2.VideoWriter(
                str(destination),
                cv2.VideoWriter_fourcc(*codec),
                fps,
                size,
                is_color,
            )
        if writer.isOpened():
            return writer
        writer.release()
    raise ValueError(f"Could not encode {destination.suffix or 'video'} output with OpenCV")


def _write_cropped_frames(
    capture: cv2.VideoCapture,
    disks: list[Detection | None],
    crop_size: tuple[int, int],
    frame_count: int,
    input_header: SerHeader,
    write_frame: Callable[[np.ndarray], None],
    description: str,
) -> None:
    source_index = 0
    with tqdm(total=frame_count, desc=description, unit="frame") as progress:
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
            disk = disks[source_index]
            if disk is not None:
                write_frame(_crop_array(frame, disk, crop_size))
            source_index += 1
            progress.update(1)
    if source_index != frame_count:
        raise ValueError("Video frame count changed between processing passes")


def crop_video_file(
    source: str | Path,
    destination: str | Path,
    *,
    margin: float = 0.5,
    min_size: int = 4,
    max_size: int | None = None,
    blackpoint_percent: float = 10.0,
    size_change_percent: float = 15.0,
    keep_all: bool = False,
    square: bool = False,
    source_format: bool = False,
) -> tuple[int, int]:
    source_path = Path(source)
    destination_path = Path(destination)
    if source_path.resolve() == destination_path.resolve():
        raise ValueError("Input and output paths must be different")
    if source_format:
        if not source_path.suffix or destination_path.suffix.lower() != source_path.suffix.lower():
            raise ValueError("Source-format output must use the source file extension")
    elif destination_path.suffix.lower() != ".ser":
        raise ValueError("Output file must use the .ser extension")
    _validate_options(margin, min_size, max_size)
    if not np.isfinite(blackpoint_percent) or not 0 < blackpoint_percent < 100:
        raise ValueError("Blackpoint percent must be greater than 0 and less than 100")
    if not np.isfinite(size_change_percent) or not 0 <= size_change_percent < 100:
        raise ValueError("Size change percent must be at least 0 and less than 100")

    capture = _capture(source_path)
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count_value = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    estimated_frame_count = (
        int(frame_count_value)
        if math.isfinite(frame_count_value) and frame_count_value > 0
        else None
    )
    if not math.isfinite(fps) or fps <= 0:
        fps = 25.0
    try:
        source_fourcc = _fourcc_string(capture.get(cv2.CAP_PROP_FOURCC))
        ok, first_frame = capture.read()
        if not ok:
            raise ValueError("Video contains no decodable frames")
        width, height, color_id = _frame_layout(first_frame)
        input_header = create_ser_header(width, height, 1, color_id)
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
                    input_header.width,
                    input_header.height,
                    input_header.color_id,
                ):
                    raise ValueError("Video frame dimensions or color format changed during decoding")
                yield frame.tobytes()
        finally:
            frame_capture.release()

    disks, _ = detect_file_frames(
        frame_factory,
        input_header,
        frame_count=estimated_frame_count,
        min_size=min_size,
        max_size=max_size,
        blackpoint_percent=blackpoint_percent,
        size_change_percent=size_change_percent,
        keep_all=keep_all,
        frame_label="video",
    )
    frame_count = len(disks)

    retained_indices = [index for index, disk in enumerate(disks) if disk is not None]
    if not retained_indices:
        raise ValueError("No planetary disk detected in any frame")
    valid_indices = [
        index for index in retained_indices if not disks[index].estimated
    ]
    if not valid_indices:
        raise ValueError("No planetary disk detected in any frame")
    output_frame_count = len(retained_indices)

    crop_width = math.ceil(
        max(disks[index].width for index in valid_indices) * (1 + margin)
    )
    crop_height = math.ceil(
        max(disks[index].height for index in valid_indices) * (1 + margin)
    )
    crop_width = max(2, crop_width)
    crop_height = max(2, crop_height)
    if square:
        crop_width = crop_height = max(crop_width, crop_height)
    if source_format or input_header.color_id in (8, 9, 10, 11):
        crop_width += crop_width % 2
        crop_height += crop_height % 2
    crop_size = (crop_width, crop_height)
    if source_format:
        output_header = None
        start_ticks = None
    else:
        output_header = create_ser_header(
            crop_width,
            crop_height,
            output_frame_count,
            input_header.color_id,
        )
        start_ticks = struct.unpack_from("<Q", output_header.raw, 170)[0]
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        capture = _capture(source_path)
        try:
            if source_format:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=destination_path.parent,
                    prefix=f".{destination_path.name}.",
                    suffix=destination_path.suffix,
                    delete=False,
                ) as temporary_file:
                    temporary_path = Path(temporary_file.name)
                writer = _open_video_writer(
                    temporary_path,
                    fps,
                    crop_size,
                    source_fourcc,
                    input_header.color_id == 101,
                )
                try:
                    _write_cropped_frames(
                        capture,
                        disks,
                        crop_size,
                        frame_count,
                        input_header,
                        writer.write,
                        "Writing video",
                    )
                finally:
                    writer.release()
            else:
                with tempfile.NamedTemporaryFile(
                    mode="wb", dir=destination_path.parent, prefix=f".{destination_path.name}.", delete=False
                ) as output_file:
                    temporary_path = Path(output_file.name)
                    output_file.write(output_header.raw)
                    _write_cropped_frames(
                        capture,
                        disks,
                        crop_size,
                        frame_count,
                        input_header,
                        lambda cropped: output_file.write(cropped.tobytes()),
                        "Writing SER",
                    )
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
    return crop_size