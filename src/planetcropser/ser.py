"""Minimal SER container parsing with byte-preserving metadata handling."""

from __future__ import annotations

import struct
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import BinaryIO

import numpy as np

HEADER_SIZE = 178
SER_MAGIC = b"LUCAM-RECORDER"
_WIDTH_OFFSET = 26
_HEIGHT_OFFSET = 30
_FRAME_COUNT_OFFSET = 38
_ENDIANNESS_OFFSET = 22
_UTC_TIMESTAMP_OFFSET = 170
_COLOR_CHANNELS = {0: 1, 8: 1, 9: 1, 10: 1, 11: 1, 100: 3, 101: 3}


@dataclass(frozen=True)
class SerHeader:
    raw: bytes
    color_id: int
    little_endian: int
    width: int
    height: int
    pixel_depth: int
    frame_count: int

    @property
    def channels(self) -> int:
        try:
            return _COLOR_CHANNELS[self.color_id]
        except KeyError as exc:
            raise ValueError(f"Unsupported SER color ID: {self.color_id}") from exc

    @property
    def bytes_per_sample(self) -> int:
        if not 1 <= self.pixel_depth <= 16:
            raise ValueError(f"Unsupported SER pixel depth: {self.pixel_depth}")
        return 1 if self.pixel_depth <= 8 else 2

    @property
    def frame_size(self) -> int:
        return self.width * self.height * self.channels * self.bytes_per_sample


def parse_header(raw: bytes) -> SerHeader:
    if len(raw) != HEADER_SIZE:
        raise ValueError(f"SER header must be {HEADER_SIZE} bytes, got {len(raw)}")

    def read_u32(offset: int) -> int:
        return struct.unpack_from("<I", raw, offset)[0]

    header = SerHeader(
        raw=raw,
        color_id=read_u32(18),
        little_endian=read_u32(22),
        width=read_u32(_WIDTH_OFFSET),
        height=read_u32(_HEIGHT_OFFSET),
        pixel_depth=read_u32(34),
        frame_count=read_u32(_FRAME_COUNT_OFFSET),
    )
    if not header.width or not header.height or not header.frame_count:
        raise ValueError("SER dimensions and frame count must be positive")
    if header.little_endian not in (0, 1):
        raise ValueError(f"Invalid SER byte-order flag: {header.little_endian}")
    _ = header.channels
    _ = header.bytes_per_sample
    return header


def file_size_error(header: SerHeader, file_size: int) -> str | None:
    """Return an error when file data or trailing bytes do not match the header."""
    expected_size = HEADER_SIZE + header.frame_count * header.frame_size
    if file_size < expected_size:
        return "frame data is incomplete"
    trailing_size = file_size - expected_size
    timestamp_size = header.frame_count * 8
    if trailing_size == 0 or trailing_size == timestamp_size:
        return None
    if trailing_size < timestamp_size:
        return "timestamp data is incomplete"
    return f"unexpected trailing data ({trailing_size} bytes)"


def header_utc_timestamp(header: SerHeader) -> datetime | None:
    """Return the header's UTC capture start, or None when it is unset or invalid."""
    ticks = struct.unpack_from("<Q", header.raw, _UTC_TIMESTAMP_OFFSET)[0]
    if not ticks:
        return None
    try:
        return datetime(1, 1, 1, tzinfo=timezone.utc) + timedelta(
            microseconds=ticks // 10
        )
    except OverflowError:
        return None


def iter_frame_bytes(stream: BinaryIO, header: SerHeader) -> Iterator[bytes]:
    for index in range(header.frame_count):
        frame = stream.read(header.frame_size)
        if len(frame) != header.frame_size:
            raise ValueError(f"SER frame {index} is truncated")
        yield frame


def decode_frame(frame: bytes, header: SerHeader) -> np.ndarray:
    if len(frame) != header.frame_size:
        raise ValueError("Frame byte count does not match SER header")
    if header.bytes_per_sample == 1:
        dtype = np.dtype("u1")
    else:
        dtype = np.dtype(">u2" if header.little_endian else "<u2")
    shape = (header.height, header.width)
    if header.channels == 3:
        shape += (3,)
    return np.frombuffer(frame, dtype=dtype).reshape(shape)


def encode_header(
    header: SerHeader,
    width: int,
    height: int,
    frame_count: int | None = None,
) -> bytes:
    raw = bytearray(header.raw)
    struct.pack_into("<I", raw, _WIDTH_OFFSET, width)
    struct.pack_into("<I", raw, _HEIGHT_OFFSET, height)
    if frame_count is not None:
        struct.pack_into("<I", raw, _FRAME_COUNT_OFFSET, frame_count)
    return bytes(raw)


def swap_pixel_endianness(header: SerHeader) -> SerHeader:
    """Return a header with the opposite pixel byte order and matching raw flag."""
    raw = bytearray(header.raw)
    little_endian = 1 - header.little_endian
    struct.pack_into("<I", raw, _ENDIANNESS_OFFSET, little_endian)
    return SerHeader(
        raw=bytes(raw),
        color_id=header.color_id,
        little_endian=little_endian,
        width=header.width,
        height=header.height,
        pixel_depth=header.pixel_depth,
        frame_count=header.frame_count,
    )


def create_ser_header(
    width: int,
    height: int,
    frame_count: int,
    color_id: int,
    pixel_depth: int = 8,
) -> SerHeader:
    raw = bytearray(HEADER_SIZE)
    raw[:14] = SER_MAGIC
    struct.pack_into(
        "<7I",
        raw,
        14,
        0,
        color_id,
        0,
        width,
        height,
        pixel_depth,
        frame_count,
    )
    now = datetime.now(timezone.utc)
    epoch = datetime(1, 1, 1, tzinfo=timezone.utc)
    delta = now - epoch
    ticks = (delta.days * 86400 + delta.seconds) * 10_000_000 + delta.microseconds * 10
    struct.pack_into("<Q", raw, 162, ticks)
    struct.pack_into("<Q", raw, 170, ticks)
    return parse_header(bytes(raw))
