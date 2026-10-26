"""Command-line interface for PlanetCropSer."""

from __future__ import annotations

import argparse
from pathlib import Path

from .processing import crop_ser_file
from .video import crop_video_file


def _radius(value: str) -> int:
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


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="planetcropser",
        description="Detect and crop a planet, the Sun, or the Moon from SER or video input.",
    )
    parser.add_argument("input", help="input SER, AVI, MP4, or other OpenCV-readable video")
    parser.add_argument("output", nargs="?", help="output SER file (default: <input>_cropped.ser)")
    parser.add_argument(
        "--margin",
        type=float,
        default=0.5,
        help="crop margin as a fraction of radius (default: 0.5)",
    )
    parser.add_argument("--min-radius", type=_radius, default=2)
    parser.add_argument("--max-radius", type=_radius)
    parser.add_argument(
        "--strategy",
        choices=("blackpoint", "box", "bright", "circle"),
        default="blackpoint",
        help="detector to use for the entire file (default: blackpoint)",
    )
    parser.add_argument(
        "--blackpoint-percent",
        type=_blackpoint_percent,
        default=10.0,
        help="blackpoint as a percentage of the brightest pixel (default: 10)",
    )
    parser.add_argument(
        "--swap-endianness",
        action="store_true",
        help="override an incorrect SER pixel byte-order flag",
    )
    args = parser.parse_args()
    output = args.output or str(
        Path(args.input).with_name(f"{Path(args.input).stem}_cropped.ser")
    )
    if Path(output).suffix.lower() != ".ser":
        parser.error("output file must use the .ser extension")
    is_ser_input = Path(args.input).suffix.lower() == ".ser"
    processor = crop_ser_file if is_ser_input else crop_video_file
    if args.swap_endianness and not is_ser_input:
        parser.error("--swap-endianness can only be used with SER input")
    try:
        options = {
            "margin": args.margin,
            "min_radius": args.min_radius,
            "max_radius": args.max_radius,
            "strategy": args.strategy,
            "blackpoint_percent": args.blackpoint_percent,
        }
        if is_ser_input:
            options["swap_endianness"] = args.swap_endianness
        dimensions = processor(args.input, output, **options)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote {output} ({dimensions[0]}x{dimensions[1]} pixels per frame)")
    return 0
