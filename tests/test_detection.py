import struct

import cv2
import numpy as np

from planetcropser.detection import Disk, detect_disk, is_fully_inside_frame
from planetcropser.processing import _smooth, crop_ser_file
from planetcropser.ser import HEADER_SIZE, parse_header


def _header(width, height):
    raw = bytearray(HEADER_SIZE)
    raw[:14] = b"LUCAM-RECORDER"
    for offset, value in ((18, 0), (22, 1), (26, width), (30, height), (34, 8), (38, 1)):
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

    dimensions = crop_ser_file(source, output)

    result = output.read_bytes()
    output_header = parse_header(result[:HEADER_SIZE])
    cropped = np.frombuffer(result[HEADER_SIZE:], dtype=np.uint8).reshape(dimensions)
    crop_center = dimensions[0] // 2
    assert dimensions[0] >= 232
    assert (output_header.width, output_header.height) == dimensions
    assert cropped[crop_center, crop_center] == 230
    assert cropped[crop_center, crop_center + 58] == 150
