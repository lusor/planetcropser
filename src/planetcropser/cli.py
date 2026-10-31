"""Command-line interface for PlanetCropSer."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from . import watch
from .pipeline import (
    DEFAULT_MAX_DROPPED_PERCENT,
    output_path_for,
    process_file,
    report_outcome,
)
from .processing import crop_ser_file, validate_output_extension
from .video import crop_video_file

logger = logging.getLogger(__name__)


def _size(value: str) -> int:
    parsed = int(value)
    if parsed < 2:
        raise argparse.ArgumentTypeError("must be at least 2 pixels")
    return parsed


def _blackpoint_percent(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number between 0 and 100") from exc
    if not 0 < parsed < 100:
        raise argparse.ArgumentTypeError("must be greater than 0 and less than 100")
    return parsed


def _size_change_percent(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number between 0 and 100") from exc
    if not 0 <= parsed < 100:
        raise argparse.ArgumentTypeError("must be at least 0 and less than 100")
    return parsed


def _dropped_percent(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number between 0 and 100") from exc
    if not 0 <= parsed <= 100:
        raise argparse.ArgumentTypeError("must be between 0 and 100")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="planetcropser",
        description=(
            "Detect and crop a planet, the Sun, or the Moon from SER or video "
            "input; also works for any bright object."
        ),
    )
    parser.add_argument(
        "input",
        help=(
            "input SER, AVI, MP4, or other OpenCV-readable video, "
            "or a directory with --watch"
        ),
    )
    parser.add_argument(
        "output",
        nargs="?",
        help=(
            "output file (default: WinJUPOS-named .ser, or the source extension "
            "with --source-format; --no-winjupos uses <input>_cropped instead)"
        ),
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.5,
        help="crop margin as a fraction of the detected box size (default: 0.5)",
    )
    parser.add_argument(
        "--min-size",
        type=_size,
        default=4,
        help="minimum detected box dimension in pixels (default: 4)",
    )
    parser.add_argument(
        "--max-size",
        type=_size,
        help="maximum detected box dimension in pixels",
    )
    parser.add_argument(
        "--blackpoint-percent",
        type=_blackpoint_percent,
        default=10.0,
        help="blackpoint as a percentage of the brightest pixel (default: 10)",
    )
    parser.add_argument(
        "--size-change-percent",
        type=_size_change_percent,
        default=15.0,
        help="maximum frame-to-frame box size change in either direction (default: 15)",
    )
    parser.add_argument(
        "--keep-all",
        action="store_true",
        help="keep every frame, using fallback detections for rejected frames",
    )
    parser.add_argument(
        "--square",
        action="store_true",
        help="crop a square using the larger detected width or height",
    )
    parser.add_argument(
        "--source-format",
        action="store_true",
        help="write video input in its source container instead of SER",
    )
    parser.add_argument(
        "--winjupos",
        "--winjupos-naming",
        dest="winjupos",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "name the default output from the source capture time in "
            "WinJUPOS format (YYYY-MM-DD-HHMM_T; default: enabled)"
        ),
    )
    parser.add_argument(
        "--swap-endianness",
        action="store_true",
        help="override an incorrect SER pixel byte-order flag",
    )
    parser.add_argument(
        "--watch",
        "--watch-dir",
        dest="watch",
        action="store_true",
        help="watch the input directory and process new SER or video files",
    )
    parser.add_argument(
        "--delete",
        action="store_true",
        help="delete the source file after successful processing",
    )
    parser.add_argument(
        "--max-dropped-percent",
        type=_dropped_percent,
        default=DEFAULT_MAX_DROPPED_PERCENT,
        help=(
            "maximum percentage of frames that may be dropped before the "
            f"source is deleted (default: {DEFAULT_MAX_DROPPED_PERCENT:g})"
        ),
    )
    args = parser.parse_args()
    input_path = Path(args.input)
    options = {
        "margin": args.margin,
        "min_size": args.min_size,
        "max_size": args.max_size,
        "blackpoint_percent": args.blackpoint_percent,
        "size_change_percent": args.size_change_percent,
        "keep_all": args.keep_all,
        "square": args.square,
    }

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if args.watch:
            if args.output:
                parser.error("--watch does not accept an explicit output path")
            return watch.watch_directory(
                input_path,
                delete=args.delete,
                source_format=args.source_format,
                winjupos=args.winjupos,
                max_dropped_percent=args.max_dropped_percent,
                swap_endianness=args.swap_endianness,
                **options,
            )

        output = args.output or str(
            output_path_for(input_path, args.source_format, args.winjupos)
        )
        validate_output_extension(input_path, output, args.source_format)
        is_ser_input = input_path.suffix.lower() == ".ser"
        if args.swap_endianness and not is_ser_input:
            parser.error("--swap-endianness can only be used with SER input")
        outcome = process_file(
            args.input,
            output,
            source_format=args.source_format,
            swap_endianness=args.swap_endianness,
            delete=args.delete,
            max_dropped_percent=args.max_dropped_percent,
            ser_processor=crop_ser_file,
            video_processor=crop_video_file,
            **options,
        )
        report_outcome(outcome, input_path, output, args.max_dropped_percent)
    except KeyboardInterrupt:
        if args.watch:
            logger.info("Stopped watching.")
            return 0
        raise
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0
