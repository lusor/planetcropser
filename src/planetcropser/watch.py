"""Poll a directory for newly completed SER and video files."""

from __future__ import annotations

import codecs
import logging
import math
import stat
import time
from pathlib import Path

import cv2

from .pipeline import (
    DEFAULT_MAX_DROPPED_PERCENT,
    output_path_for,
    process_file,
    report_outcome,
)
from .processing import CropResult
from .ser import HEADER_SIZE, SER_MAGIC, file_size_error, parse_header

logger = logging.getLogger(__name__)

SLEEP_SECONDS = 10.0
STABLE_SECONDS = 10.0
TEXT_SAMPLE_SIZE = 4096
TEXT_PRINTABLE_RATIO = 0.9
VIDEO_SUFFIXES = {
    ".3gp",
    ".avi",
    ".flv",
    ".m2ts",
    ".m4v",
    ".mkv",
    ".mov",
    ".mp4",
    ".mpeg",
    ".mpg",
    ".mts",
    ".ogv",
    ".ts",
    ".webm",
    ".wmv",
}


class _LogSpacing:
    __slots__ = ("seen", "waiting")

    def __init__(self) -> None:
        self.seen = False
        self.waiting = False


def _mark_message(spacing: _LogSpacing) -> None:
    spacing.seen = True
    spacing.waiting = False


def _log_message(
    spacing: _LogSpacing,
    level: int,
    message: str,
    *args: object,
) -> None:
    logger.log(level, message, *args)
    _mark_message(spacing)


def _log_waiting(spacing: _LogSpacing, source: Path, reason: str | None) -> None:
    if spacing.seen and not spacing.waiting:
        logger.info("")
    logger.info("Waiting for %s: %s", source, reason)
    spacing.seen = True
    spacing.waiting = True


def _open_file_identities() -> set[tuple[int, int]]:
    """Collect (device, inode) pairs for regular files open on Linux."""
    identities: set[tuple[int, int]] = set()
    proc = Path("/proc")
    if not proc.is_dir():
        return identities
    try:
        processes = list(proc.iterdir())
    except OSError:
        return identities
    for process in processes:
        if not process.name.isdigit():
            continue
        try:
            descriptors = list((process / "fd").iterdir())
        except OSError:
            continue
        for descriptor in descriptors:
            try:
                status = descriptor.stat()
            except OSError:
                continue
            if stat.S_ISREG(status.st_mode):
                identities.add((status.st_dev, status.st_ino))
    return identities


def _ser_is_complete(path: Path, size: int) -> str | None:
    if size < HEADER_SIZE:
        return "header is incomplete"
    try:
        with path.open("rb") as source:
            raw = source.read(HEADER_SIZE)
    except OSError as exc:
        return f"cannot read header: {exc}"
    if len(raw) != HEADER_SIZE:
        return "header is incomplete"
    if raw[:14] != SER_MAGIC:
        return "not a SER file"
    try:
        header = parse_header(raw)
    except ValueError as exc:
        return str(exc)

    return file_size_error(header, size)


def _video_is_complete(path: Path, size: int) -> str | None:
    if size == 0:
        return "file is empty"
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return "video is not readable yet"
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        ok, frame = capture.read()
        if not ok or frame is None or frame.size == 0:
            return "no frame can be decoded yet"
        if math.isfinite(frame_count) and frame_count > 1:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_count) - 1)
            ok, _ = capture.read()
            if not ok:
                return "last frame cannot be decoded yet"
    finally:
        capture.release()
    return None


def _looks_like_text(path: Path) -> bool:
    try:
        with path.open("rb") as source:
            sample = source.read(TEXT_SAMPLE_SIZE)
    except OSError:
        return False
    if not sample or b"\x00" in sample:
        return False
    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        text = decoder.decode(sample)
    except UnicodeDecodeError:
        return False
    if not text:
        return False
    printable = sum(
        character.isprintable() or character in "\t\n\r\f\v\x1b"
        for character in text
    )
    return printable / len(text) >= TEXT_PRINTABLE_RATIO


def _video_is_readable(path: Path) -> bool:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return False
        ok, frame = capture.read()
        return bool(ok and frame is not None and frame.size)
    finally:
        capture.release()


def check_file_complete(
    path: str | Path,
    *,
    stable_seconds: float = STABLE_SECONDS,
    now: float | None = None,
    open_identities: set[tuple[int, int]] | None = None,
) -> tuple[bool, str | None]:
    """Return whether a file is finished being written, with a reason if not."""
    source = Path(path)
    try:
        status = source.stat()
    except OSError as exc:
        return False, f"cannot stat file: {exc}"
    current_time = time.time() if now is None else now
    age = current_time - status.st_mtime
    if age < stable_seconds:
        return False, f"modified {age:.1f} seconds ago"
    identities = _open_file_identities() if open_identities is None else open_identities
    if (status.st_dev, status.st_ino) in identities:
        return False, "file is still open by another process"

    if source.suffix.lower() == ".ser":
        reason = _ser_is_complete(source, status.st_size)
    else:
        reason = _video_is_complete(source, status.st_size)
    return reason is None, reason


def is_file_complete(
    path: str | Path,
    *,
    stable_seconds: float = STABLE_SECONDS,
    now: float | None = None,
    open_identities: set[tuple[int, int]] | None = None,
) -> bool:
    return check_file_complete(
        path,
        stable_seconds=stable_seconds,
        now=now,
        open_identities=open_identities,
    )[0]


def _candidate_files(directory: Path) -> list[Path]:
    candidates = []
    try:
        entries = list(directory.iterdir())
    except OSError:
        return candidates
    for entry in entries:
        if entry.name.startswith(".") or entry.is_symlink():
            continue
        try:
            if not entry.is_file():
                continue
        except OSError:
            continue
        suffix = entry.suffix.lower()
        if suffix == ".gif":
            continue
        if suffix != ".ser" and suffix not in VIDEO_SUFFIXES:
            if _looks_like_text(entry) or not _video_is_readable(entry):
                continue
        candidates.append(entry)

    def sort_key(item: Path) -> tuple[float, str]:
        try:
            return item.stat().st_mtime, item.name
        except OSError:
            return 0.0, item.name

    candidates.sort(key=sort_key)
    return candidates


def _process_file(
    source: Path,
    destination: Path,
    *,
    source_format: bool,
    delete: bool,
    max_dropped_percent: float,
    eclipse_stats: bool,
    crop_options: dict,
) -> CropResult:
    outcome = process_file(
        source,
        destination,
        source_format=source_format,
        delete=delete,
        max_dropped_percent=max_dropped_percent,
        **crop_options,
    )
    report_outcome(
        outcome,
        source,
        destination,
        max_dropped_percent,
        eclipse_stats=eclipse_stats,
    )
    return outcome.result


def process_pending_files(
    directory: str | Path,
    *,
    delete: bool = False,
    source_format: bool = False,
    winjupos: bool = True,
    max_dropped_percent: float = DEFAULT_MAX_DROPPED_PERCENT,
    eclipse_stats: bool = True,
    stable_seconds: float = STABLE_SECONDS,
    seen: set[str] | None = None,
    existing: set[str] | None = None,
    created_outputs: set[str] | None = None,
    now: float | None = None,
    _log_spacing: _LogSpacing | None = None,
    **crop_options,
) -> int:
    """Process every complete, unprocessed file in a directory once.

    ``existing`` holds paths that were present when watching began. Those files
    are never processed. ``created_outputs`` holds output paths written by this
    watcher so they are not picked up as new inputs.

    Returns the number of files processed successfully.
    """
    watch_path = Path(directory)
    processed_paths = seen if seen is not None else set()
    existing_paths = set() if existing is None else existing
    output_paths = set() if created_outputs is None else created_outputs
    spacing = _LogSpacing() if _log_spacing is None else _log_spacing
    current_time = time.time() if now is None else now
    open_identities = _open_file_identities()
    processed = 0
    for source in _candidate_files(watch_path):
        key = str(source.resolve())
        if key in existing_paths or key in output_paths or key in processed_paths:
            continue
        destination = output_path_for(source, source_format, winjupos)
        if destination.exists():
            _log_message(
                spacing,
                logging.INFO,
                "Skipping %s: output already exists",
                source,
            )
            processed_paths.add(key)
            continue
        complete, reason = check_file_complete(
            source,
            stable_seconds=stable_seconds,
            now=current_time,
            open_identities=open_identities,
        )
        if not complete:
            _log_waiting(spacing, source, reason)
            continue
        logger.info("")
        _log_message(spacing, logging.INFO, "Processing %s", source)
        try:
            _process_file(
                source,
                destination,
                source_format=source_format,
                delete=delete,
                max_dropped_percent=max_dropped_percent,
                eclipse_stats=eclipse_stats,
                crop_options=crop_options,
            )
        except Exception as exc:
            _log_message(
                spacing,
                logging.ERROR,
                "Failed to process %s: %s",
                source,
                exc,
            )
            processed_paths.add(key)
            continue
        _mark_message(spacing)
        output_paths.add(str(destination.resolve()))
        processed_paths.add(key)
        processed += 1
    return processed


def watch_directory(
    directory: str | Path,
    *,
    delete: bool = False,
    source_format: bool = False,
    winjupos: bool = True,
    max_dropped_percent: float = DEFAULT_MAX_DROPPED_PERCENT,
    eclipse_stats: bool = True,
    stable_seconds: float = STABLE_SECONDS,
    sleep_seconds: float = SLEEP_SECONDS,
    max_iterations: int | None = None,
    **crop_options,
) -> int:
    """Poll a directory continuously, sleeping after every scan."""
    watch_path = Path(directory)
    if not watch_path.is_dir():
        raise ValueError(f"Watch path is not a directory: {watch_path}")
    try:
        existing = {str(entry.resolve()) for entry in watch_path.iterdir()}
    except OSError:
        existing = set()
    spacing = _LogSpacing()
    _log_message(
        spacing,
        logging.INFO,
        "Watching %s for new SER and video files",
        watch_path,
    )
    seen: set[str] = set()
    created_outputs: set[str] = set()
    iterations = 0
    while max_iterations is None or iterations < max_iterations:
        iterations += 1
        process_pending_files(
            watch_path,
            delete=delete,
            source_format=source_format,
            winjupos=winjupos,
            max_dropped_percent=max_dropped_percent,
            eclipse_stats=eclipse_stats,
            stable_seconds=stable_seconds,
            seen=seen,
            existing=existing,
            created_outputs=created_outputs,
            _log_spacing=spacing,
            **crop_options,
        )
        time.sleep(sleep_seconds)
    return 0
