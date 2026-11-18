"""Command-line interface for PlanetCropSer."""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path

from . import watch
from .eclipse_stats import report_eclipse_quality
from .pipeline import (
    DEFAULT_MAX_DROPPED_PERCENT,
    output_path_for,
    process_file,
    report_outcome,
)
from .gif import GifResult, create_gif
from .processing import crop_ser_file, validate_output_extension
from .video import crop_video_file

logger = logging.getLogger(__name__)

class _ExplicitWinjuposAction(argparse.BooleanOptionalAction):
    def __call__(self, parser, namespace, values, option_string=None):
        super().__call__(parser, namespace, values, option_string)
        namespace.winjupos_explicit = True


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


def _gif_duration(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive number of seconds") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive number of seconds")
    return parsed


def _gif_fps(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive frame rate") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive frame rate")
    return parsed


def _gif_stretch_percent(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be greater than 0 and at most 100") from exc
    if not math.isfinite(parsed) or not 0 < parsed <= 100:
        raise argparse.ArgumentTypeError("must be greater than 0 and at most 100")
    return parsed


def _gif_white_balance(value: str) -> str | tuple[float, float, float]:
    text = value.strip().lower()
    if text in {"none", "gray-world", "white-patch"}:
        return text
    parts = text.split(",")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            "must be none, gray-world, white-patch, or R,G,B"
        )
    try:
        gains = tuple(float(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "must be none, gray-world, white-patch, or R,G,B"
        ) from exc
    if any(not math.isfinite(gain) or gain <= 0 for gain in gains):
        raise argparse.ArgumentTypeError(
            "must be none, gray-world, white-patch, or positive R,G,B"
        )
    return (gains[0], gains[1], gains[2])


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
            "output file (default: WinJUPOS-named .ser, the source extension "
            "with --source-format, or <input>.gif with --gif; --no-winjupos "
            "uses <input>_cropped instead)"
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
        "--eclipse",
        action="store_true",
        help=(
            "fit the bright object's circular limb when it is partially "
            "eclipsed and crop a square around that circle"
        ),
    )
    parser.add_argument(
        "--no-eclipse-stats",
        action="store_true",
        help="suppress the eclipse circle-quality report after processing",
    )
    parser.add_argument(
        "--gif",
        action="store_true",
        help="write an animated GIF instead of SER or video output",
    )
    parser.add_argument(
        "--gif-duration",
        type=_gif_duration,
        default=None,
        metavar="SECONDS",
        help="GIF duration in seconds (default: 10)",
    )
    parser.add_argument(
        "--gif-fps",
        type=_gif_fps,
        default=None,
        metavar="FPS",
        help="GIF frame rate (default: 10)",
    )
    parser.add_argument(
        "--gif-stretch-percent",
        type=_gif_stretch_percent,
        default=None,
        metavar="PERCENT",
        help="brightest GIF pixel as a percentage of the 8-bit range (default: 100)",
    )
    parser.add_argument(
        "--gif-white-balance",
        type=_gif_white_balance,
        default=None,
        metavar="none|gray-world|white-patch|R,G,B",
        help=(
            "GIF white balance (default: gray-world for Bayer SER, none "
            "otherwise)"
        ),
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
        action=_ExplicitWinjuposAction,
        default=True,
        help=(
            "name the default output from the source capture time in "
            "WinJUPOS format (YYYY-MM-DD-HHMM_T; default: enabled, but "
            "disabled by --eclipse unless explicitly set)"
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
        default=None,
        help=(
            "maximum percentage of frames that may be dropped before the "
            f"source is deleted (default: {DEFAULT_MAX_DROPPED_PERCENT:g}; "
            "requires --delete)"
        ),
    )
    args = parser.parse_args()
    winjupos = args.winjupos
    if args.eclipse and not getattr(args, "winjupos_explicit", False):
        winjupos = False
    input_path = Path(args.input)
    gif_options = (
        args.gif_duration,
        args.gif_fps,
        args.gif_stretch_percent,
        args.gif_white_balance,
    )
    if not args.gif and any(value is not None for value in gif_options):
        parser.error("--gif-* options require --gif")
    if args.eclipse and args.square:
        parser.error("--eclipse cannot be used with --square")
    if args.no_eclipse_stats and not args.eclipse:
        parser.error("--no-eclipse-stats requires --eclipse")
    if args.max_dropped_percent is not None and not args.delete:
        parser.error("--max-dropped-percent requires --delete")
    max_dropped_percent = (
        DEFAULT_MAX_DROPPED_PERCENT
        if args.max_dropped_percent is None
        else args.max_dropped_percent
    )
    eclipse_stats = not args.no_eclipse_stats
    options = {
        "margin": args.margin,
        "min_size": args.min_size,
        "max_size": args.max_size,
        "blackpoint_percent": args.blackpoint_percent,
        "size_change_percent": args.size_change_percent,
        "keep_all": args.keep_all,
        "square": args.square,
        "eclipse": args.eclipse,
    }

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if args.gif:
            if args.watch:
                parser.error("--gif cannot be used with --watch")
            if args.delete:
                parser.error("--gif cannot be used with --delete")
            if args.source_format:
                parser.error("--gif cannot be used with --source-format")
            if getattr(args, "winjupos_explicit", False):
                parser.error("--gif cannot be used with WinJUPOS naming")
            is_ser_input = input_path.suffix.lower() == ".ser"
            if args.swap_endianness and not is_ser_input:
                parser.error("--swap-endianness can only be used with SER input")
            output_path = (
                Path(args.output)
                if args.output
                else input_path.with_suffix(".gif")
            )
            if output_path.suffix.lower() != ".gif":
                parser.error("GIF output must use the .gif extension")
            result = create_gif(
                input_path,
                output_path,
                duration=args.gif_duration if args.gif_duration is not None else 10.0,
                fps=args.gif_fps if args.gif_fps is not None else 10.0,
                stretch_percent=(
                    args.gif_stretch_percent
                    if args.gif_stretch_percent is not None
                    else 100.0
                ),
                white_balance=args.gif_white_balance,
                swap_endianness=args.swap_endianness,
                **options,
            )
            assert isinstance(result, GifResult)
            logger.info(
                "Wrote %s (%dx%d pixels, %d frames)",
                output_path,
                result.width,
                result.height,
                result.output_frame_count,
            )
            if eclipse_stats:
                report_eclipse_quality(result.eclipse_frames)
            return 0

        if args.watch:
            if args.output:
                parser.error("--watch does not accept an explicit output path")
            if not input_path.is_dir():
                raise ValueError(f"Watch path is not a directory: {input_path}")
            return watch.watch_directory(
                input_path,
                delete=args.delete,
                source_format=args.source_format,
                winjupos=winjupos,
                max_dropped_percent=max_dropped_percent,
                eclipse_stats=eclipse_stats,
                swap_endianness=args.swap_endianness,
                **options,
            )

        output = args.output or str(
            output_path_for(input_path, args.source_format, winjupos)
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
            max_dropped_percent=max_dropped_percent,
            ser_processor=crop_ser_file,
            video_processor=crop_video_file,
            **options,
        )
        report_outcome(
            outcome,
            input_path,
            output,
            max_dropped_percent,
            eclipse_stats=eclipse_stats,
        )
    except KeyboardInterrupt:
        if args.watch:
            logger.info("Stopped watching.")
            return 0
        raise
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0
