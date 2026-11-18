"""Shared single-file processing pipeline for one-shot and watch modes."""

from __future__ import annotations

import logging
import re
import struct
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .eclipse_stats import report_eclipse_quality
from .processing import CropResult, DeletionOutcome, crop_ser_file, delete_source
from .ser import HEADER_SIZE, header_utc_timestamp, parse_header
from .video import crop_video_file

logger = logging.getLogger(__name__)

DEFAULT_MAX_DROPPED_PERCENT = 1.0
_WINJUPOS_STEM = re.compile(
    r"(?<!\d)(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})-"
    r"(?P<hour>\d{2})(?P<minute>\d{2})_(?P<tenth>\d)(?!\d)"
)


@dataclass(frozen=True)
class ProcessOutcome:
    result: CropResult
    deletion: DeletionOutcome | None = None
    deletion_error: OSError | None = None


def _timestamp_from_filename(source_path: Path) -> datetime | None:
    match = _WINJUPOS_STEM.search(source_path.stem)
    if match is None:
        return None
    try:
        return datetime(
            int(match["year"]),
            int(match["month"]),
            int(match["day"]),
            int(match["hour"]),
            int(match["minute"]),
            int(match["tenth"]) * 6,
            tzinfo=timezone.utc,
        )
    except ValueError:
        return None


def _timestamp_from_ser(source_path: Path) -> datetime | None:
    try:
        with source_path.open("rb") as source:
            raw = source.read(HEADER_SIZE)
        if len(raw) != HEADER_SIZE:
            return None
        header = parse_header(raw)
    except (OSError, ValueError):
        return None
    start = header_utc_timestamp(header)
    if start is None or header.frame_count < 2:
        return start

    timestamp_size = header.frame_count * 8
    frames_end = HEADER_SIZE + header.frame_count * header.frame_size
    try:
        file_size = source_path.stat().st_size
        if file_size < frames_end + timestamp_size:
            return start
        with source_path.open("rb") as source:
            source.seek(file_size - timestamp_size)
            raw_timestamps = source.read(timestamp_size)
    except OSError:
        return start
    if len(raw_timestamps) != timestamp_size:
        return start

    first = struct.unpack_from("<Q", raw_timestamps, 0)[0]
    last = struct.unpack_from("<Q", raw_timestamps, timestamp_size - 8)[0]
    if last <= first:
        return start
    return start + timedelta(microseconds=(last - first) // 20)


def _descriptive_stem(source_path: Path) -> str:
    stem = source_path.stem
    match = _WINJUPOS_STEM.search(stem)
    if match is not None:
        stem = f"{stem[:match.start()]}{stem[match.end():]}"
        stem = stem.strip("-_ .")
    return stem


def source_timestamp(source: str | Path) -> datetime:
    """Return the source capture time in UTC for WinJUPOS naming."""
    source_path = Path(source)
    timestamp = _timestamp_from_filename(source_path)
    if timestamp is None and source_path.suffix.lower() == ".ser":
        timestamp = _timestamp_from_ser(source_path)
    if timestamp is None:
        try:
            timestamp = datetime.fromtimestamp(
                source_path.stat().st_mtime, tz=timezone.utc
            )
        except OSError:
            timestamp = datetime.now(timezone.utc)
    return timestamp


def winjupos_stem(timestamp: datetime) -> str:
    """Format a UTC timestamp as a WinJUPOS filename stem."""
    timestamp = timestamp.astimezone(timezone.utc)
    return (
        f"{timestamp.year:04d}-{timestamp.month:02d}-{timestamp.day:02d}-"
        f"{timestamp.hour:02d}{timestamp.minute:02d}_{timestamp.second // 6}"
    )


def output_path_for(
    source: str | Path,
    source_format: bool = False,
    winjupos: bool = True,
) -> Path:
    """Return the default output path for a source file."""
    source_path = Path(source)
    suffix = source_path.suffix if source_format else ".ser"
    if winjupos:
        stem = winjupos_stem(source_timestamp(source_path))
        description = _descriptive_stem(source_path)
        if description:
            stem = f"{stem}_{description}"
        return source_path.with_name(f"{stem}_cropped{suffix}")
    return source_path.with_name(f"{source_path.stem}_cropped{suffix}")


def process_file(
    source: str | Path,
    destination: str | Path,
    *,
    source_format: bool = False,
    swap_endianness: bool = False,
    delete: bool = False,
    max_dropped_percent: float = DEFAULT_MAX_DROPPED_PERCENT,
    ser_processor=crop_ser_file,
    video_processor=crop_video_file,
    **crop_options,
) -> ProcessOutcome:
    """Run the appropriate processor and optionally delete the source."""
    source_path = Path(source)
    if not source_path.is_file():
        raise ValueError(f"Input file does not exist: {source_path}")
    if source_path.suffix.lower() == ".gif":
        raise ValueError("GIF input is not supported")
    options = dict(crop_options)
    options.pop("return_stats", None)
    if source_path.suffix.lower() == ".ser":
        options.pop("source_format", None)
        options["swap_endianness"] = swap_endianness
        processor = ser_processor
    else:
        options.pop("swap_endianness", None)
        options["source_format"] = source_format
        processor = video_processor
    result = processor(source, destination, return_stats=True, **options)
    if isinstance(result, tuple):
        result = CropResult(result[0], result[1], 1, 1)
    deletion = None
    deletion_error = None
    if delete:
        deletion, deletion_error = delete_source(
            source, result, max_dropped_percent
        )
    return ProcessOutcome(result, deletion, deletion_error)


def report_outcome(
    outcome: ProcessOutcome,
    source: str | Path,
    destination: str | Path,
    max_dropped_percent: float,
    *,
    eclipse_stats: bool = True,
) -> None:
    """Emit the shared processing and deletion report through logging."""
    logger.info(
        "Wrote %s (%dx%d pixels per frame)",
        destination,
        outcome.result.width,
        outcome.result.height,
    )
    if eclipse_stats:
        report_eclipse_quality(outcome.result.eclipse_frames)
    report = deletion_report(outcome, source, max_dropped_percent)
    if report is not None:
        level, message = report
        getattr(logger, level)(message)


def deletion_report(
    outcome: ProcessOutcome,
    source: str | Path,
    max_dropped_percent: float,
) -> tuple[str, str] | None:
    """Return the logging level and message for a deletion outcome."""
    if outcome.deletion is None:
        return None
    result = outcome.result
    if outcome.deletion is DeletionOutcome.KEPT:
        return (
            "warning",
            f"Keeping {source}: dropped {result.dropped_frame_count} of "
            f"{result.source_frame_count} frames ({result.dropped_percent:.1f}%), "
            f"exceeding the {max_dropped_percent:g}% limit",
        )
    if outcome.deletion is DeletionOutcome.FAILED:
        return ("error", f"Could not delete {source}: {outcome.deletion_error}")
    return ("info", f"Deleted {source}")
