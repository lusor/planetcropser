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
        choices=("bright", "circle"),
        default="bright",
        help="detector to use for the entire file (default: bright)",
    )
    args = parser.parse_args()
    output = args.output or str(
        Path(args.input).with_name(f"{Path(args.input).stem}_cropped.ser")
    )
    if Path(output).suffix.lower() != ".ser":
        parser.error("output file must use the .ser extension")
    processor = crop_ser_file if Path(args.input).suffix.lower() == ".ser" else crop_video_file
    try:
        dimensions = processor(
            args.input,
            output,
            margin=args.margin,
            min_radius=args.min_radius,
            max_radius=args.max_radius,
            strategy=args.strategy,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote {output} ({dimensions[0]}x{dimensions[1]} pixels per frame)")
    return 0
