import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

import planetcropser.detection as detection
from planetcropser.detection import (
    Detection,
    detect_blackpoint_disk,
    detect_file_frames,
    is_fully_inside_frame,
)
from planetcropser.processing import crop_ser_file
from planetcropser.ser import (
    HEADER_SIZE,
    create_ser_header,
    iter_frame_bytes,
    parse_header,
)


def _header(width, height, pixel_depth=8, little_endian=0):
    raw = bytearray(HEADER_SIZE)
    raw[:14] = b"LUCAM-RECORDER"
    for offset, value in (
        (18, 0),
        (22, little_endian),
        (26, width),
        (30, height),
        (34, pixel_depth),
        (38, 1),
    ):
        struct.pack_into("<I", raw, offset, value)
    return parse_header(bytes(raw))


def test_blackpoint_detects_single_bright_object():
    frame = np.zeros((160, 160), dtype=np.uint8)
    cv2.circle(frame, (80, 82), 30, 210, -1)

    disk = detect_blackpoint_disk(frame.tobytes(), _header(160, 160))

    assert disk is not None
    assert abs(disk.x - 80) < 1
    assert abs(disk.y - 82) < 1
    assert 58 <= disk.width <= 62
    assert 58 <= disk.height <= 62
    assert not disk.clipped


def test_blackpoint_flags_object_clipped_by_frame_edge():
    frame = np.zeros((120, 120), dtype=np.uint8)
    cv2.circle(frame, (20, 60), 25, 220, -1)

    disk = detect_blackpoint_disk(frame.tobytes(), _header(120, 120))

    assert disk is not None
    assert disk.clipped
    assert not is_fully_inside_frame(disk, 120, 120)


def test_blackpoint_preserves_rectangular_box_dimensions():
    frame = np.zeros((120, 160), dtype=np.uint8)
    cv2.rectangle(frame, (30, 10), (129, 29), 220, -1)

    disk = detect_blackpoint_disk(frame.tobytes(), _header(160, 120))

    assert disk is not None
    assert disk.width == 100
    assert disk.height == 20
    assert is_fully_inside_frame(disk, 160, 120)


@pytest.mark.parametrize(
    ("pixel_depth", "dtype", "brightness"),
    [(8, np.uint8, 200), (16, np.uint16, 50000)],
)
def test_blackpoint_uses_the_same_detection_for_8_and_16_bit_frames(
    pixel_depth, dtype, brightness
):
    frame = np.zeros((120, 160), dtype=dtype)
    cv2.rectangle(frame, (50, 35), (105, 84), brightness, -1)
    frame[10, 10] = np.iinfo(dtype).max

    disk = detect_blackpoint_disk(
        frame.tobytes(), _header(160, 120, pixel_depth=pixel_depth)
    )

    assert disk is not None
    assert disk.x == 78
    assert disk.y == 60
    assert disk.width == 56
    assert disk.height == 50


def test_blackpoint_thresholds_at_configured_percent_of_native_maximum():
    frame = np.zeros((120, 160), dtype=np.uint16)
    cv2.rectangle(frame, (50, 35), (105, 84), 50000, -1)
    frame[10, 10] = 60000
    header = _header(160, 120, pixel_depth=16, little_endian=0)

    disk = detect_blackpoint_disk(frame.astype("<u2").tobytes(), header)

    assert disk is not None
    assert disk.width == 56
    assert disk.height == 50
    assert disk.x == 78
    assert disk.y == 60


def test_blackpoint_percent_changes_threshold_and_is_validated():
    frame = np.zeros((120, 160), dtype=np.uint16)
    cv2.rectangle(frame, (50, 35), (105, 84), 5000, -1)
    frame[10, 10] = 60000
    frame_bytes = frame.astype("<u2").tobytes()
    header = _header(160, 120, pixel_depth=16)

    assert detect_blackpoint_disk(
        frame_bytes, header, blackpoint_percent=10
    ) is None
    disk = detect_blackpoint_disk(
        frame_bytes, header, blackpoint_percent=5
    )
    assert disk is not None
    assert (disk.width, disk.height) == (56, 50)

    with pytest.raises(ValueError, match="Blackpoint percent"):
        detect_blackpoint_disk(frame_bytes, header, blackpoint_percent=0)


def test_blackpoint_measures_saturn1_frame_one():
    source = Path(__file__).resolve().parents[1] / "testfiles" / "saturn1.ser"
    with source.open("rb") as stream:
        header = parse_header(stream.read(HEADER_SIZE))
        frame = next(iter_frame_bytes(stream, header))

    disk = detect_blackpoint_disk(frame, header)

    assert disk is not None
    assert (disk.width, disk.height) == (141, 62)
    assert is_fully_inside_frame(disk, header.width, header.height)


def test_blackpoint_rejects_ambiguous_components_and_unstable_tracks():
    ambiguous = np.zeros((120, 180), dtype=np.uint8)
    cv2.circle(ambiguous, (50, 60), 20, 220, -1)
    cv2.circle(ambiguous, (130, 60), 20, 220, -1)

    assert detect_blackpoint_disk(ambiguous.tobytes(), _header(180, 120)) is None

    frame = np.zeros((160, 160), dtype=np.uint8)
    cv2.circle(frame, (80, 80), 20, 220, -1)
    previous = detect_blackpoint_disk(frame.tobytes(), _header(160, 160))
    assert previous is not None

    changed_size = np.zeros_like(frame)
    cv2.circle(changed_size, (80, 80), 45, 220, -1)
    assert detect_blackpoint_disk(
        changed_size.tobytes(), _header(160, 160), previous=previous
    ) is None

    jumped = np.zeros_like(frame)
    cv2.circle(jumped, (145, 80), 20, 220, -1)
    assert detect_blackpoint_disk(
        jumped.tobytes(), _header(160, 160), previous=previous
    ) is None


def test_blackpoint_respects_size_limits():
    frame = np.zeros((160, 160), dtype=np.uint8)
    cv2.circle(frame, (80, 80), 20, 220, -1)
    frame_bytes = frame.tobytes()
    header = _header(160, 160)

    assert detect_blackpoint_disk(frame_bytes, header, min_size=50) is None
    assert detect_blackpoint_disk(frame_bytes, header, max_size=30) is None
    assert detect_blackpoint_disk(frame_bytes, header, min_size=30, max_size=50) is not None


def test_blackpoint_does_not_retain_noise_only_frames():
    rng = np.random.default_rng(42)
    frame = np.clip(
        50 + rng.normal(0, 3, (120, 160)), 0, 255
    ).astype(np.uint8)
    header = _header(160, 120)

    disks, _ = detect_file_frames(
        lambda: iter((frame.tobytes(),)),
        header,
        frame_count=1,
    )

    assert disks == [None]


def test_blackpoint_detects_representative_frames_in_sample_recordings():
    testfiles = Path(__file__).resolve().parents[1] / "testfiles"
    for name in ("saturn1.ser", "saturn2.ser"):
        with (testfiles / name).open("rb") as stream:
            header = parse_header(stream.read(HEADER_SIZE))
            sample_indices = sorted({0, header.frame_count // 2, header.frame_count - 1})
            previous = None
            for index in sample_indices:
                stream.seek(HEADER_SIZE + index * header.frame_size)
                disk = detect_blackpoint_disk(
                    stream.read(header.frame_size), header, previous=previous
                )
                assert disk is not None, f"{name} frame {index} was not detected"
                assert is_fully_inside_frame(disk, header.width, header.height)
                previous = disk

    capture = cv2.VideoCapture(str(testfiles / "sun1.mp4"))
    assert capture.isOpened()
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_indices = sorted({0, total_frames // 2, total_frames - 1})
    previous = None
    for index in sample_indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        assert ok
        height, width = frame.shape[:2]
        header = create_ser_header(width, height, 1, 101)
        disk = detect_blackpoint_disk(frame.tobytes(), header, previous=previous)
        assert disk is not None, f"sun1.mp4 frame {index} was not detected"
        assert is_fully_inside_frame(disk, width, height)
        previous = disk
    capture.release()


def test_detection_normalizes_big_endian_pixels_without_changing_values():
    frame = np.zeros((120, 120), dtype=np.uint16)
    cv2.circle(frame, (60, 60), 28, 50000, -1)
    little_header = _header(120, 120, pixel_depth=16, little_endian=0)
    big_header = _header(120, 120, pixel_depth=16, little_endian=1)

    little_frame = frame.astype("<u2").tobytes()
    big_frame = frame.astype(">u2").tobytes()
    decoded = detection._gray(big_frame, big_header)

    assert decoded.dtype.isnative
    np.testing.assert_array_equal(decoded, frame)

    little_disk = detect_blackpoint_disk(little_frame, little_header)
    big_disk = detect_blackpoint_disk(big_frame, big_header)
    assert little_disk == big_disk


def test_detection_pipeline_uses_blackpoint_detector_for_every_frame(monkeypatch):
    seen = []

    def fake_detector(*args, **kwargs):
        seen.append(args[0])
        return Detection(40, 50, 20, 20)

    monkeypatch.setattr(detection, "detect_blackpoint_disk", fake_detector)

    disks, clipped = detect_file_frames(
        lambda: iter((b"frame-1", b"frame-2")),
        _header(100, 100),
        frame_count=2,
    )

    assert seen == [b"frame-1", b"frame-2"]
    assert len(disks) == 2
    assert clipped == [False, False]


def test_visibility_rejects_clipped_target_but_not_margin():
    complete = Detection(50, 50, 36, 36)
    clipped = Detection(17, 50, 36, 36)
    flagged = Detection(50, 50, 36, 36, clipped=True)

    assert is_fully_inside_frame(complete, 100, 100)
    assert not is_fully_inside_frame(clipped, 100, 100)
    assert not is_fully_inside_frame(flagged, 100, 100)


def test_saturn_crop_uses_detected_box(tmp_path):
    frame = np.zeros((160, 240), dtype=np.uint8)
    cv2.rectangle(frame, (62, 60), (177, 99), 150, -1)
    cv2.rectangle(frame, (102, 62), (137, 97), 230, -1)
    source = tmp_path / "saturn.ser"
    output = tmp_path / "saturn-crop.ser"
    source.write_bytes(_header(240, 160).raw + frame.tobytes())

    dimensions = crop_ser_file(source, output, margin=1.0)

    result = output.read_bytes()
    output_header = parse_header(result[:HEADER_SIZE])
    cropped = np.frombuffer(result[HEADER_SIZE:], dtype=np.uint8).reshape(
        (dimensions[1], dimensions[0])
    )
    center_x = dimensions[0] // 2
    center_y = dimensions[1] // 2
    assert dimensions[0] >= 232
    assert (output_header.width, output_header.height) == dimensions
    assert cropped[center_y, center_x] == 230
