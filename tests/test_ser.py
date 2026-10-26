import struct

import cv2
import numpy as np

import planetcropser.detection as detection
from planetcropser.detection import Disk
from planetcropser.processing import crop_ser_file
from planetcropser.ser import HEADER_SIZE, parse_header


def _write_ser(path, frames, width, height, timestamps=b""):
    header = bytearray(HEADER_SIZE)
    header[:14] = b"LUCAM-RECORDER"
    for offset, value in ((14, 0), (18, 0), (22, 1), (26, width), (30, height), (34, 8), (38, len(frames))):
        struct.pack_into("<I", header, offset, value)
    header[42:53] = b"test-cam-01"
    path.write_bytes(bytes(header) + b"".join(frame.tobytes() for frame in frames) + timestamps)
    return bytes(header)


def test_crop_preserves_header_metadata_pixels_and_trailing_timestamps(tmp_path, monkeypatch):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    frames = [np.arange(16, dtype=np.uint8).reshape(4, 4)]
    timestamps = struct.pack("<QQ", 123456, 789012)
    original_header = _write_ser(source, frames, 4, 4, timestamps)

    detections = iter([Disk(2, 2, 1)])
    monkeypatch.setattr(detection, "detect_bright_disk", lambda *args, **kwargs: next(detections))

    dimensions = crop_ser_file(source, output, margin=0, strategy="bright")

    result = output.read_bytes()
    output_header = parse_header(result[:HEADER_SIZE])
    assert dimensions == (2, 2)
    assert (output_header.width, output_header.height, output_header.frame_count) == (2, 2, 1)
    assert result[:26] == original_header[:26]
    assert result[34:HEADER_SIZE] == original_header[34:HEADER_SIZE]
    assert np.frombuffer(result[HEADER_SIZE:HEADER_SIZE + 4], dtype=np.uint8).tolist() == [5, 6, 9, 10]
    assert result[-len(timestamps):] == timestamps


def test_default_strategy_crops_a_bright_object_using_its_box(tmp_path):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    frame = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(frame, (50, 50), 20, 230, -1)
    _write_ser(source, [frame], 100, 100)

    crop_ser_file(source, output, margin=0.5)

    output_header = parse_header(output.read_bytes()[:HEADER_SIZE])
    assert output_header.frame_count == 1
    assert 60 <= output_header.width <= 64
    assert output_header.width == output_header.height


def test_default_strategy_preserves_rectangular_object_dimensions(tmp_path):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    frame = np.zeros((120, 160), dtype=np.uint8)
    cv2.rectangle(frame, (50, 50), (109, 69), 230, -1)
    _write_ser(source, [frame], 160, 120)

    dimensions = crop_ser_file(source, output, margin=0.5)

    output_header = parse_header(output.read_bytes()[:HEADER_SIZE])
    assert dimensions == (90, 30)
    assert (output_header.width, output_header.height) == (90, 30)


def test_auto_crop_pads_margin_at_edges_without_resizing(tmp_path, monkeypatch):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    frame = np.arange(1600, dtype=np.uint8).reshape(40, 40)
    _write_ser(source, [frame], 40, 40)
    detections = iter([Disk(5, 20, 5)])
    monkeypatch.setattr(detection, "detect_bright_disk", lambda *args, **kwargs: next(detections))

    crop_ser_file(source, output, strategy="bright")

    output_header = parse_header(output.read_bytes()[:HEADER_SIZE])
    pixels = np.frombuffer(
        output.read_bytes()[HEADER_SIZE:], dtype=np.uint8
    ).reshape(output_header.height, output_header.width)
    assert np.all(pixels[:, :2] == 0)
    assert pixels[8, 2] == frame[20, 0]


def test_crop_preserves_big_endian_16_bit_samples(tmp_path, monkeypatch):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    header = bytearray(HEADER_SIZE)
    header[:14] = b"LUCAM-RECORDER"
    for offset, value in ((18, 0), (22, 1), (26, 4), (30, 4), (34, 16), (38, 1)):
        struct.pack_into("<I", header, offset, value)
    frame = np.arange(16, dtype=">u2").reshape(4, 4)
    source.write_bytes(bytes(header) + frame.tobytes())

    detections = iter([Disk(2, 2, 1)])
    monkeypatch.setattr(detection, "detect_bright_disk", lambda *args, **kwargs: next(detections))

    crop_ser_file(source, output, margin=0, strategy="bright")

    result = output.read_bytes()
    output_header = parse_header(result[:HEADER_SIZE])
    pixels = np.frombuffer(result[HEADER_SIZE:HEADER_SIZE + 8], dtype=">u2")
    assert (output_header.width, output_header.height) == (2, 2)
    assert pixels.tolist() == [5, 6, 9, 10]


def test_swap_endianness_corrects_wrong_header_and_preserves_pixel_values(
    tmp_path, monkeypatch
):
    source = tmp_path / "wrong-endianness.ser"
    output = tmp_path / "corrected.ser"
    header = bytearray(HEADER_SIZE)
    header[:14] = b"LUCAM-RECORDER"
    for offset, value in ((18, 0), (22, 1), (26, 4), (30, 4), (34, 16), (38, 1)):
        struct.pack_into("<I", header, offset, value)
    frame = np.arange(16, dtype="<u2").reshape(4, 4)
    source.write_bytes(bytes(header) + frame.tobytes())
    monkeypatch.setattr(
        detection,
        "detect_bright_disk",
        lambda *args, **kwargs: Disk(2, 2, 1),
    )

    dimensions = crop_ser_file(
        source, output, margin=0, strategy="bright", swap_endianness=True
    )

    result = output.read_bytes()
    output_header = parse_header(result[:HEADER_SIZE])
    pixels = np.frombuffer(result[HEADER_SIZE:HEADER_SIZE + 8], dtype="<u2")
    assert dimensions == (2, 2)
    assert output_header.little_endian == 0
    assert pixels.tolist() == [5, 6, 9, 10]


def test_ser_drops_unrecognized_frame_and_keeps_matching_timestamps(tmp_path, caplog):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    planet = np.zeros((160, 160), dtype=np.uint8)
    cv2.circle(planet, (80, 80), 30, 230, -1)
    blank = np.zeros_like(planet)
    timestamps = struct.pack("<QQQ", 100, 200, 300)
    _write_ser(source, [planet, blank, planet], 160, 160, timestamps)

    crop_ser_file(source, output, margin=0, strategy="bright")

    result = output.read_bytes()
    output_header = parse_header(result[:HEADER_SIZE])
    timestamp_offset = HEADER_SIZE + output_header.frame_size * output_header.frame_count
    output_timestamps = struct.unpack_from("<2Q", result, timestamp_offset)
    assert output_header.frame_count == 2
    assert output_timestamps == (100, 300)
    assert "Dropping SER frame 2" in caplog.text


def test_ser_drops_detected_planet_clipped_by_frame_edge(tmp_path, caplog, monkeypatch):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    frames = [np.full((160, 160), value, dtype=np.uint8) for value in (1, 2, 3)]
    _write_ser(source, frames, 160, 160)
    detections = iter([Disk(80, 80, 30), Disk(20, 80, 30), Disk(80, 80, 30)])
    monkeypatch.setattr(detection, "detect_bright_disk", lambda *args, **kwargs: next(detections))
    monkeypatch.setattr(
        detection,
        "detect_disk",
        lambda frame, *args, **kwargs: Disk(80, 80, 30) if frame != frames[1].tobytes() else Disk(20, 80, 30),
    )

    crop_ser_file(source, output, margin=0, strategy="bright")

    output_header = parse_header(output.read_bytes()[:HEADER_SIZE])
    assert output_header.frame_count == 2
    assert "Dropping SER frame 2: planet or rings are clipped" in caplog.text
