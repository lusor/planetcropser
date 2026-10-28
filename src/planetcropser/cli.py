"""Command-line interface for PlanetCropSer."""

from __future__ import annotations

import argparse
from pathlib import Path

from .processing import crop_ser_file
from .video import crop_video_file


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


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="planetcropser",
        description="Detect and crop a planet, the Sun, or the Moon from SER or video input.",
    )
    parser.add_argument("input", help="input SER, AVI, MP4, or other OpenCV-readable video")
    parser.add_argument(
        "output",
        nargs="?",
        help="output file (default: <input>_cropped.ser, or the source extension with --source-format)",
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
        "--swap-endianness",
        action="store_true",
        help="override an incorrect SER pixel byte-order flag",
    )
    args = parser.parse_args()
    input_path = Path(args.input)
    output_suffix = input_path.suffix if args.source_format else ".ser"
    output = args.output or str(
        input_path.with_name(f"{input_path.stem}_cropped{output_suffix}")
    )
    if args.source_format:
        if Path(output).suffix.lower() != input_path.suffix.lower():
            parser.error("source-format output must use the source file extension")
    elif Path(output).suffix.lower() != ".ser":
        parser.error("output file must use the .ser extension")
    is_ser_input = input_path.suffix.lower() == ".ser"
    processor = crop_ser_file if is_ser_input else crop_video_file
    if args.swap_endianness and not is_ser_input:
        parser.error("--swap-endianness can only be used with SER input")
    try:
        options = {
            "margin": args.margin,
            "min_size": args.min_size,
            "max_size": args.max_size,
            "blackpoint_percent": args.blackpoint_percent,
            "size_change_percent": args.size_change_percent,
            "keep_all": args.keep_all,
            "square": args.square,
        }
        if is_ser_input:
            options["swap_endianness"] = args.swap_endianness
        else:
            options["source_format"] = args.source_format
        dimensions = processor(args.input, output, **options)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote {output} ({dimensions[0]}x{dimensions[1]} pixels per frame)")
    return 0
