"""Two-pass SER detection and lossless-resolution crop writing."""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .adjust import (
    RawAdjustment,
    apply_raw_adjustment,
    compute_raw_adjustment,
    normalize_white_balance,
    resolve_adjustment,
)
from .detection import Detection, detect_file_frames
from .eclipse_stats import EclipseFrameDiagnostic
from .ser import (
    HEADER_SIZE,
    SerHeader,
    decode_frame,
    encode_header,
    file_size_error,
    iter_frame_bytes,
    parse_header,
    swap_pixel_endianness,
)


@dataclass(frozen=True)
class CropResult:
    width: int
    height: int
    source_frame_count: int
    output_frame_count: int
    eclipse_frames: tuple[EclipseFrameDiagnostic, ...] | None = None

    @property
    def dropped_frame_count(self) -> int:
        return self.source_frame_count - self.output_frame_count

    @property
    def dropped_percent(self) -> float:
        if not self.source_frame_count:
            return 0.0
        return self.dropped_frame_count * 100.0 / self.source_frame_count


class DeletionOutcome(Enum):
    DELETED = "deleted"
    KEPT = "kept"
    FAILED = "failed"


def delete_source(
    source: str | Path,
    result: CropResult,
    max_dropped_percent: float,
) -> tuple[DeletionOutcome, OSError | None]:
    """Delete a processed source unless too many frames were dropped."""
    if result.dropped_percent > max_dropped_percent:
        return DeletionOutcome.KEPT, None
    try:
        Path(source).unlink()
    except OSError as exc:
        return DeletionOutcome.FAILED, exc
    return DeletionOutcome.DELETED, None


def _validate_paths(source_path: Path, destination_path: Path) -> None:
    if source_path.resolve() == destination_path.resolve():
        raise ValueError("Input and output paths must be different")


def validate_output_extension(
    source: str | Path,
    destination: str | Path,
    source_format: bool,
) -> None:
    """Validate that the output extension matches the requested format."""
    source_path = Path(source)
    destination_path = Path(destination)
    if source_format:
        if (
            not source_path.suffix
            or destination_path.suffix.lower() != source_path.suffix.lower()
        ):
            raise ValueError(
                "Source-format output must use the source file extension"
            )
    elif destination_path.suffix.lower() != ".ser":
        raise ValueError("Output file must use the .ser extension")


def _validate_options(
    margin: float,
    min_size: int,
    max_size: int | None,
    blackpoint_percent: float,
    size_change_percent: float,
    *,
    eclipse: bool = False,
    square: bool = False,
) -> None:
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("Margin must be non-negative")
    if min_size < 2 or (max_size is not None and max_size < min_size):
        raise ValueError("Size limits must satisfy 2 <= min_size <= max_size")
    if not np.isfinite(blackpoint_percent) or not 0 < blackpoint_percent < 100:
        raise ValueError("Blackpoint percent must be greater than 0 and less than 100")
    if not np.isfinite(size_change_percent) or not 0 <= size_change_percent < 100:
        raise ValueError("Size change percent must be at least 0 and less than 100")
    if eclipse and square:
        raise ValueError("--square cannot be used with --eclipse")


def _detect_frames(
    frame_factory,
    header: SerHeader,
    *,
    frame_count: int | None,
    min_size: int,
    max_size: int | None,
    blackpoint_percent: float,
    size_change_percent: float,
    keep_all: bool,
    eclipse: bool,
    frame_label: str,
    eclipse_diagnostics: list[EclipseFrameDiagnostic] | None = None,
) -> list[Detection | None]:
    disks, _ = detect_file_frames(
        frame_factory,
        header,
        frame_count=frame_count,
        min_size=min_size,
        max_size=max_size,
        blackpoint_percent=blackpoint_percent,
        size_change_percent=size_change_percent,
        keep_all=keep_all,
        eclipse=eclipse,
        frame_label=frame_label,
        eclipse_diagnostics=eclipse_diagnostics,
    )
    return disks


def _retained_and_valid_indices(
    disks: list[Detection | None],
) -> tuple[list[int], list[int]]:
    retained = [index for index, disk in enumerate(disks) if disk is not None]
    valid = [index for index in retained if not disks[index].estimated]
    if not valid:
        raise ValueError("No target detected in any frame")
    return retained, valid


def _crop_size(
    disks: list[Detection | None],
    valid_indices: list[int],
    margin: float,
    square: bool,
    *,
    align_to_even: bool = False,
) -> tuple[int, int]:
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
    if align_to_even:
        crop_width += crop_width % 2
        crop_height += crop_height % 2
    return crop_width, crop_height


def _crop(
    frame: bytes,
    header: SerHeader,
    center: Detection,
    size: int | tuple[int, int],
    adjustment: RawAdjustment | None = None,
    max_value: float = 255.0,
) -> bytes:
    image = decode_frame(frame, header)
    cropped = _crop_array(image, center, size, header.color_id in (8, 9, 10, 11))
    if adjustment is not None:
        cropped = apply_raw_adjustment(cropped, header.color_id, adjustment, max_value)
    return cropped.tobytes()


def _crop_array(
    image: np.ndarray,
    center: Detection,
    size: int | tuple[int, int],
    align_to_even: bool = False,
) -> np.ndarray:
    crop_width, crop_height = (size, size) if isinstance(size, int) else size
    x0 = round(center.x - crop_width / 2)
    y0 = round(center.y - crop_height / 2)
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


def crop_ser_file(
    source: str | Path,
    destination: str | Path,
    *,
    margin: float = 0.5,
    min_size: int = 4,
    max_size: int | None = None,
    blackpoint_percent: float = 10.0,
    size_change_percent: float = 15.0,
    keep_all: bool = False,
    swap_endianness: bool = False,
    square: bool = False,
    eclipse: bool = False,
    stretch_percent: float | None = None,
    white_balance: str | tuple[float, float, float] | None = None,
    return_stats: bool = False,
) -> tuple[int, int] | CropResult:
    source_path = Path(source)
    destination_path = Path(destination)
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
    normalized_white_balance = normalize_white_balance(white_balance)

    with source_path.open("rb") as input_file:
        header = parse_header(input_file.read(HEADER_SIZE))
        size_error = file_size_error(header, os.fstat(input_file.fileno()).st_size)
        if size_error is not None:
            raise ValueError(size_error)
        if swap_endianness:
            if header.bytes_per_sample == 1:
                raise ValueError("--swap-endianness requires 16-bit SER pixels")
            header = swap_pixel_endianness(header)

        def frame_factory():
            input_file.seek(HEADER_SIZE)
            yield from iter_frame_bytes(input_file, header)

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
        trailing = input_file.read()

    retained_indices, valid_indices = _retained_and_valid_indices(disks)
    trailing = _filter_frame_timestamps(trailing, header.frame_count, retained_indices)

    crop_width, crop_height = _crop_size(
        disks,
        valid_indices,
        margin,
        square,
        align_to_even=header.color_id in (8, 9, 10, 11),
    )
    crop_size = (crop_width, crop_height)
    mode, effective_stretch = resolve_adjustment(
        header.color_id,
        stretch_percent,
        normalized_white_balance,
    )
    max_value = 255.0 if header.bytes_per_sample == 1 else 65535.0
    adjustment: RawAdjustment | None = None
    if effective_stretch is not None:
        def cropped_frames():
            with source_path.open("rb") as stats_file:
                stats_file.seek(HEADER_SIZE)
                for index, frame in enumerate(iter_frame_bytes(stats_file, header)):
                    disk = disks[index]
                    if disk is not None:
                        image = decode_frame(frame, header)
                        yield _crop_array(
                            image,
                            disk,
                            crop_size,
                            header.color_id in (8, 9, 10, 11),
                        )

        adjustment = compute_raw_adjustment(
            cropped_frames(),
            header.color_id,
            mode,
            effective_stretch,
            max_value,
        )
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
                    for index, frame in enumerate(iter_frame_bytes(input_file, header)):
                        disk = disks[index]
                        if disk is not None:
                            output_file.write(
                                _crop(
                                    frame,
                                    header,
                                    disk,
                                    crop_size,
                                    adjustment,
                                    max_value,
                                )
                            )
                        progress.update(1)
                output_file.write(trailing)
        os.chmod(temporary_path, source_path.stat().st_mode)
        os.replace(temporary_path, destination_path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    if return_stats:
        return CropResult(
            crop_width,
            crop_height,
            header.frame_count,
            len(retained_indices),
            tuple(eclipse_diagnostics) if eclipse_diagnostics is not None else None,
        )
    return crop_size


def _filter_frame_timestamps(
    trailing: bytes,
    source_frame_count: int,
    retained_indices: list[int],
) -> bytes:
    timestamp_size = source_frame_count * 8
    if len(trailing) != timestamp_size:
        return trailing
    if len(retained_indices) == source_frame_count:
        return trailing
    retained_timestamps = b"".join(
        trailing[index * 8 : (index + 1) * 8] for index in retained_indices
    )
    return retained_timestamps
