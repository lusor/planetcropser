"""Shared single-file processing pipeline for one-shot and watch modes."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from .processing import CropResult, DeletionOutcome, crop_ser_file, delete_source
from .video import crop_video_file

logger = logging.getLogger(__name__)

DEFAULT_MAX_DROPPED_PERCENT = 20.0


@dataclass(frozen=True)
class ProcessOutcome:
    result: CropResult
    deletion: DeletionOutcome | None = None
    deletion_error: OSError | None = None


def output_path_for(source: str | Path, source_format: bool = False) -> Path:
    """Return the default output path for a source file."""
    source_path = Path(source)
    suffix = source_path.suffix if source_format else ".ser"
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
) -> None:
    """Emit the shared processing and deletion report through logging."""
    logger.info(
        "Wrote %s (%dx%d pixels per frame)",
        destination,
        outcome.result.width,
        outcome.result.height,
    )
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
