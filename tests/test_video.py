import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

import planetcropser.detection as detection
from planetcropser.detection import Detection
from planetcropser.ser import HEADER_SIZE, decode_frame, parse_header
from planetcropser.video import crop_video_file


@pytest.mark.parametrize(("suffix", "codec"), [(".avi", "MJPG"), (".mp4", "mp4v")])
def test_video_drops_unrecognized_frames_and_writes_ser_timestamps(
    tmp_path, suffix, codec, caplog
):
    source = tmp_path / f"saturn{suffix}"
    output = tmp_path / "saturn-cropped.ser"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*codec), 10, (240, 160))
    if not writer.isOpened():
        pytest.skip("OpenCV MJPEG AVI writer is unavailable")
    for frame_index in range(3):
        frame = np.zeros((160, 240, 3), dtype=np.uint8)
        if frame_index != 1:
            cv2.ellipse(frame, (120, 80), (58, 20), 0, 0, 360, (150, 150, 150), 4)
            cv2.circle(frame, (120, 80), 18, (230, 230, 230), -1)
        writer.write(frame)
    writer.release()
    probe = cv2.VideoCapture(str(source))
    readable = probe.isOpened() and probe.read()[0]
    probe.release()
    if not readable:
        pytest.skip(f"OpenCV cannot decode {suffix} in this environment")

    dimensions = crop_video_file(source, output, margin=1.0)

    result = output.read_bytes()
    header = parse_header(result[:HEADER_SIZE])
    frame_size = header.frame_size
    timestamps_offset = HEADER_SIZE + frame_size * header.frame_count
    timestamps = struct.unpack_from("<2Q", result, timestamps_offset)
    first_frame = np.frombuffer(
        result[HEADER_SIZE:HEADER_SIZE + frame_size], dtype=np.uint8
    ).reshape((dimensions[1], dimensions[0], 3))
    center_x = dimensions[0] // 2
    center_y = dimensions[1] // 2
    assert dimensions[0] >= 232
    assert (header.width, header.height, header.frame_count) == (*dimensions, 2)
    assert (header.color_id, header.pixel_depth, header.little_endian) == (101, 8, 1)
    assert int(first_frame[center_y, center_x].mean()) > 200
    assert timestamps[0] > 0
    assert timestamps[1] - timestamps[0] == 2_000_000
    assert "Dropping video frame 2" in caplog.text


def test_video_drops_detected_planet_clipped_by_frame_edge(tmp_path, caplog, monkeypatch):
    source = tmp_path / "clipped.avi"
    output = tmp_path / "clipped.ser"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (80, 80))
    if not writer.isOpened():
        pytest.skip("OpenCV MJPEG AVI writer is unavailable")
    for _ in range(3):
        writer.write(np.zeros((80, 80, 3), dtype=np.uint8))
    writer.release()
    detections = iter(
        [
            Detection(40, 40, 20, 20),
            Detection(5, 40, 20, 20),
            Detection(40, 40, 20, 20),
        ]
    )
    monkeypatch.setattr(
        detection, "detect_blackpoint_disk", lambda *args, **kwargs: next(detections)
    )

    crop_video_file(source, output, margin=0)

    output_header = parse_header(output.read_bytes()[:HEADER_SIZE])
    assert output_header.frame_count == 2
    assert "Dropping video frame 2: planet or rings are clipped" in caplog.text


def test_zero_margin_crop_keeps_sun1_frame_four_inside(tmp_path):
    source = Path(__file__).resolve().parents[1] / "testfiles" / "sun1.mp4"
    output = tmp_path / "sun1.ser"

    dimensions = crop_video_file(source, output, margin=0)

    result = output.read_bytes()
    header = parse_header(result[:HEADER_SIZE])
    offset = HEADER_SIZE + 3 * header.frame_size
    frame = decode_frame(result[offset : offset + header.frame_size], header)
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    mask = gray > gray.max() * 0.1
    _, xs = np.nonzero(mask)

    assert xs.min() > 0
    assert xs.max() < dimensions[0] - 1


def test_video_default_detection_preserves_rectangular_object_dimensions(tmp_path):
    source = tmp_path / "rectangle.avi"
    output = tmp_path / "rectangle.ser"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    if not writer.isOpened():
        pytest.skip("OpenCV MJPEG AVI writer is unavailable")
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    cv2.rectangle(frame, (50, 50), (109, 69), (230, 230, 230), -1)
    writer.write(frame)
    writer.release()

    dimensions = crop_video_file(source, output, margin=0.5)

    output_header = parse_header(output.read_bytes()[:HEADER_SIZE])
    assert dimensions[0] > dimensions[1]
    assert output_header.width == dimensions[0]
    assert output_header.height == dimensions[1]