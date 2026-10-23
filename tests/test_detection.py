import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

import planetcropser.detection as detection
from planetcropser.detection import (
    Disk,
    detect_bright_disk,
    detect_disk,
    detect_file_frames,
    is_fully_inside_frame,
)
from planetcropser.processing import _smooth, crop_ser_file
from planetcropser.ser import HEADER_SIZE, decode_frame, iter_frame_bytes, parse_header


def _header(width, height, pixel_depth=8):
    raw = bytearray(HEADER_SIZE)
    raw[:14] = b"LUCAM-RECORDER"
    for offset, value in (
        (18, 0),
        (22, 1),
        (26, width),
        (30, height),
        (34, pixel_depth),
        (38, 1),
    ):
        struct.pack_into("<I", raw, offset, value)
    return parse_header(bytes(raw))


def test_detects_outer_limb_of_partially_eclipsed_disk():
    frame = np.zeros((160, 160), dtype=np.uint8)
    center = (79, 81)
    cv2.circle(frame, center, 38, 230, -1)
    cv2.circle(frame, (101, 81), 23, 0, -1)

    disk = detect_disk(frame.tobytes(), _header(160, 160))

    assert disk is not None
    assert abs(disk.x - center[0]) < 6
    assert abs(disk.y - center[1]) < 6
    assert abs(disk.radius - 38) < 7
    assert is_fully_inside_frame(disk, 160, 160)


def test_first_saturn_frames_are_detectable_without_false_clipping():
    source = Path(__file__).resolve().parents[1] / "testfiles" / "saturn1.ser"
    with source.open("rb") as stream:
        header = parse_header(stream.read(HEADER_SIZE))

        def frame_factory():
            stream.seek(HEADER_SIZE)
            for index, frame in enumerate(iter_frame_bytes(stream, header)):
                if index == 3:
                    break
                yield frame

        disks, clipped, strategy = detect_file_frames(
            frame_factory,
            header,
            frame_count=3,
            min_radius=2,
            max_radius=None,
            strategy="bright",
        )

    assert strategy == "bright regions"
    assert len(disks) == 3
    assert all(disk is not None for disk in disks)
    assert clipped == [False, False, False]
    for disk in disks:
        assert 25 <= disk.radius <= 45
        assert abs(disk.x - header.width / 2) < 20
        assert abs(disk.y - header.height / 2) < 20
        assert 60 <= disk.crop_radius <= 85


def test_saturn2_frame_2177_is_detected_after_similar_frame_2176():
    source = Path(__file__).resolve().parents[1] / "testfiles" / "saturn2.ser"
    with source.open("rb") as stream:
        header = parse_header(stream.read(HEADER_SIZE))
        stream.seek(HEADER_SIZE + 2175 * header.frame_size)
        frames = iter_frame_bytes(stream, header)
        previous_frame = decode_frame(next(frames), header)
        target_frame = decode_frame(next(frames), header)

    previous = detect_bright_disk(previous_frame.tobytes(), header)
    disk = detect_bright_disk(target_frame.tobytes(), header, previous=previous)

    assert previous is not None
    assert disk is not None
    assert not disk.clipped
    assert abs(disk.x - previous.x) < 10
    assert abs(disk.y - previous.y) < 10
    assert abs(disk.radius - previous.radius) < 15


def test_visibility_rejects_clipped_globe_or_ring_but_not_margin():
    eclipse = Disk(40, 50, 20)
    clipped_globe = Disk(19, 50, 20)
    complete_elliptical_ring = Disk(50, 50, 18, extent=55)
    clipped_ring = Disk(50, 50, 18, extent=55, clipped=True)

    assert is_fully_inside_frame(eclipse, 100, 100)
    assert not is_fully_inside_frame(clipped_globe, 100, 100)
    assert is_fully_inside_frame(complete_elliptical_ring, 100, 100)
    assert not is_fully_inside_frame(clipped_ring, 100, 100)


def test_center_smoothing_suppresses_isolated_detection_jump():
    detections = [Disk(x, 50, 20) for x in (40, 41, 40, 180, 42, 41, 40)]

    smoothed = _smooth(detections)

    assert smoothed[3].x == 41
    assert max(abs(smoothed[index].x - smoothed[index - 1].x) for index in range(1, 7)) < 2


def test_detects_disk_from_a_crescent_arc():
    frame = np.zeros((160, 160), dtype=np.uint8)
    center = (80, 80)
    cv2.circle(frame, center, 38, 230, -1)
    cv2.circle(frame, (102, 80), 35, 0, -1)

    disk = detect_disk(frame.tobytes(), _header(160, 160))

    assert disk is not None
    assert abs(disk.x - center[0]) < 6
    assert abs(disk.y - center[1]) < 6
    assert abs(disk.radius - 38) < 7


@pytest.mark.parametrize(
    ("pixel_depth", "dtype", "brightness"),
    [(8, np.uint8, 230), (16, np.uint16, 60000)],
)
def test_bright_region_strategy_fits_eclipsed_sun_limb(pixel_depth, dtype, brightness):
    frame = np.zeros((160, 160), dtype=dtype)
    center = (79, 81)
    cv2.circle(frame, center, 38, brightness, -1)
    cv2.circle(frame, (101, 81), 23, 0, -1)

    disk = detect_bright_disk(frame.tobytes(), _header(160, 160, pixel_depth))

    assert disk is not None
    assert abs(disk.x - center[0]) < 6
    assert abs(disk.y - center[1]) < 6
    assert abs(disk.radius - 38) < 7


@pytest.mark.parametrize(
    ("pixel_depth", "dtype", "planet_brightness", "ring_brightness"),
    [(8, np.uint8, 230, 150), (16, np.uint16, 60000, 40000)],
)
def test_bright_strategy_detects_globe_and_rings(
    pixel_depth, dtype, planet_brightness, ring_brightness
):
    frame = np.zeros((160, 240), dtype=dtype)
    center = (120, 80)
    cv2.ellipse(frame, center, (58, 20), 0, 0, 360, ring_brightness, 4)
    cv2.circle(frame, center, 18, planet_brightness, -1)

    disk = detect_bright_disk(frame.tobytes(), _header(240, 160, pixel_depth))

    assert disk is not None
    assert abs(disk.x - center[0]) < 4
    assert abs(disk.y - center[1]) < 4
    assert 15 <= disk.radius <= 24
    assert disk.crop_radius >= 55


def test_bright_strategy_accepts_16_bit_ser_frames():
    frame = np.zeros((120, 120), dtype=np.uint16)
    cv2.circle(frame, (60, 60), 28, 60000, -1)
    cv2.circle(frame, (76, 60), 15, 0, -1)

    disk = detect_bright_disk(frame.tobytes(), _header(120, 120, pixel_depth=16))

    assert disk is not None
    assert abs(disk.x - 60) < 5
    assert abs(disk.y - 60) < 5
    assert abs(disk.radius - 28) < 6


def test_selected_strategy_is_used_for_entire_file_without_fallback(monkeypatch):
    factory_calls = []

    def frame_factory():
        factory_calls.append(True)
        yield from (b"frame-1", b"frame-2", b"frame-3")

    def bright_detector(frame, header, previous, min_radius, max_radius):
        if frame == b"frame-2":
            return None
        return Disk(20, 20, 10)

    def circle_detector(*args, **kwargs):
        raise AssertionError("circle strategy must not run when bright is selected")

    monkeypatch.setattr(detection, "detect_bright_disk", bright_detector)
    monkeypatch.setattr(detection, "detect_disk", circle_detector)

    disks, clipped, strategy = detect_file_frames(
        frame_factory,
        _header(100, 100),
        frame_count=3,
        min_radius=2,
        max_radius=None,
        strategy="bright",
    )

    assert len(factory_calls) == 1
    assert strategy == "bright regions"
    assert len(disks) == 3
    assert [disk.x if disk else None for disk in disks] == [20, None, 20]
    assert clipped == [False, False, False]


def test_initial_detection_prefers_bright_sun_over_larger_dark_occultor(monkeypatch):
    frame = np.zeros((100, 120), dtype=np.uint8)
    cv2.circle(frame, (35, 50), 20, 230, -1)
    candidates = np.array([[[35, 50, 20], [83, 50, 21]]], dtype=np.float32)
    monkeypatch.setattr(cv2, "HoughCircles", lambda *args, **kwargs: candidates)

    disk = detect_disk(frame.tobytes(), _header(120, 100))

    assert disk is not None
    assert abs(disk.x - 35) < 1
    assert abs(disk.y - 50) < 1


def test_tracking_prefers_bright_target_over_nearer_dark_circle(monkeypatch):
    frame = np.zeros((100, 120), dtype=np.uint8)
    cv2.circle(frame, (35, 50), 20, 230, -1)
    candidates = np.array([[[35, 50, 20], [83, 50, 21]]], dtype=np.float32)
    monkeypatch.setattr(cv2, "HoughCircles", lambda *args, **kwargs: candidates)

    disk = detect_disk(frame.tobytes(), _header(120, 100), previous=Disk(83, 50, 21))

    assert disk is not None
    assert abs(disk.x - 35) < 1
    assert abs(disk.y - 50) < 1


def test_tracking_rejects_bright_spot_with_implausible_radius_change(monkeypatch):
    frame = np.zeros((100, 120), dtype=np.uint8)
    cv2.circle(frame, (40, 50), 30, 150, -1)
    cv2.circle(frame, (65, 45), 4, 255, -1)
    candidates = np.array([[[40, 50, 30], [65, 45, 4]]], dtype=np.float32)
    monkeypatch.setattr(cv2, "HoughCircles", lambda *args, **kwargs: candidates)

    disk = detect_disk(frame.tobytes(), _header(120, 100), previous=Disk(40, 50, 30))

    assert disk is not None
    assert abs(disk.x - 40) < 1
    assert abs(disk.y - 50) < 1
    assert abs(disk.radius - 30) < 1


def test_centers_on_saturn_globe_and_keeps_ring_extent():
    frame = np.zeros((160, 240), dtype=np.uint8)
    center = (120, 80)
    cv2.ellipse(frame, center, (58, 20), 0, 0, 360, 150, 4)
    cv2.circle(frame, center, 18, 230, -1)

    disk = detect_disk(frame.tobytes(), _header(240, 160))

    assert disk is not None
    assert abs(disk.x - center[0]) < 4
    assert abs(disk.y - center[1]) < 4
    assert abs(disk.radius - 18) < 3
    assert disk.crop_radius >= 58


def test_detector_marks_ring_touching_source_edge_as_clipped():
    frame = np.zeros((100, 240), dtype=np.uint8)
    center = (200, 50)
    cv2.ellipse(frame, center, (58, 20), 0, 0, 360, 150, 4)
    cv2.circle(frame, center, 18, 230, -1)

    disk = detect_disk(frame.tobytes(), _header(240, 100))

    assert disk is not None
    assert disk.clipped
    assert not is_fully_inside_frame(disk, 240, 100)


def test_saturn_crop_includes_ring_system_and_centers_globe(tmp_path):
    frame = np.zeros((160, 240), dtype=np.uint8)
    center = (120, 80)
    cv2.ellipse(frame, center, (58, 20), 0, 0, 360, 150, 4)
    cv2.circle(frame, center, 18, 230, -1)
    source = tmp_path / "saturn.ser"
    output = tmp_path / "saturn-crop.ser"
    source.write_bytes(_header(240, 160).raw + frame.tobytes())

    dimensions = crop_ser_file(source, output, strategy="circle", margin=1.0)

    result = output.read_bytes()
    output_header = parse_header(result[:HEADER_SIZE])
    cropped = np.frombuffer(result[HEADER_SIZE:], dtype=np.uint8).reshape(dimensions)
    crop_center = dimensions[0] // 2
    assert dimensions[0] >= 232
    assert (output_header.width, output_header.height) == dimensions
    assert cropped[crop_center, crop_center] == 230
    assert cropped[crop_center, crop_center + 58] == 150
