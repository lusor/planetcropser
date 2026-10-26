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
from planetcropser.ser import (
    HEADER_SIZE,
    create_ser_header,
    decode_frame,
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


def test_first_saturn_frames_are_detectable_with_box_strategy():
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
            strategy="box",
        )

    assert strategy == "box"
    assert len(disks) == 3
    assert all(disk is not None for disk in disks)
    assert clipped == [False, False, False]
    for disk in disks:
        assert 120 <= disk.box_width <= 150
        assert 45 <= disk.box_height <= 65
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

    little_disk = detection.detect_box_disk(little_frame, little_header)
    big_disk = detection.detect_box_disk(big_frame, big_header)
    assert little_disk == big_disk


def test_box_strategy_detects_single_bright_object_and_flags_edge_clipping():
    frame = np.zeros((160, 160), dtype=np.uint8)
    cv2.circle(frame, (80, 82), 30, 210, -1)
    cv2.circle(frame, (112, 82), 20, 0, -1)

    disk = detection.detect_box_disk(frame.tobytes(), _header(160, 160))

    assert disk is not None
    assert abs(disk.x - 80) < 6
    assert abs(disk.y - 82) < 6
    assert 24 <= disk.radius <= 38
    assert not disk.clipped

    clipped = np.zeros((120, 120), dtype=np.uint8)
    cv2.circle(clipped, (20, 60), 25, 220, -1)
    clipped_disk = detection.detect_box_disk(clipped.tobytes(), _header(120, 120))

    assert clipped_disk is not None
    assert clipped_disk.clipped

    wide_and_shallow = np.zeros((120, 160), dtype=np.uint8)
    cv2.rectangle(wide_and_shallow, (30, 10), (129, 29), 220, -1)
    rectangle_disk = detection.detect_box_disk(
        wide_and_shallow.tobytes(), _header(160, 120)
    )
    assert rectangle_disk is not None
    assert is_fully_inside_frame(rectangle_disk, 160, 120)


@pytest.mark.parametrize(
    ("pixel_depth", "dtype", "brightness"),
    [(8, np.uint8, 200), (16, np.uint16, 50000)],
)
def test_box_strategy_uses_the_same_detection_for_8_and_16_bit_frames(
    pixel_depth, dtype, brightness
):
    frame = np.zeros((120, 160), dtype=dtype)
    cv2.rectangle(frame, (50, 35), (105, 84), brightness, -1)
    frame[10, 10] = np.iinfo(dtype).max

    disk = detection.detect_box_disk(
        frame.tobytes(), _header(160, 120, pixel_depth=pixel_depth)
    )

    assert disk is not None
    assert abs(disk.x - 78) <= 1
    assert abs(disk.y - 60) <= 1
    assert 27 <= disk.radius <= 29


def test_blackpoint_strategy_thresholds_at_configured_percent_of_native_maximum():
    frame = np.zeros((120, 160), dtype=np.uint16)
    cv2.rectangle(frame, (50, 35), (105, 84), 50000, -1)
    frame[10, 10] = 60000
    header = _header(160, 120, pixel_depth=16, little_endian=0)

    disk = detection.detect_blackpoint_disk(frame.astype("<u2").tobytes(), header)

    assert disk is not None
    assert disk.box_width == 56
    assert disk.box_height == 50
    assert disk.x == 78
    assert disk.y == 60


def test_blackpoint_strategy_measures_saturn1_frame_one():
    source = Path(__file__).resolve().parents[1] / "testfiles" / "saturn1.ser"
    with source.open("rb") as stream:
        header = parse_header(stream.read(HEADER_SIZE))
        frame = next(iter_frame_bytes(stream, header))

    disk = detection.detect_blackpoint_disk(frame, header)

    assert disk is not None
    assert (disk.box_width, disk.box_height) == (141, 62)
    assert is_fully_inside_frame(disk, header.width, header.height)


def test_blackpoint_percent_changes_threshold_and_is_validated():
    frame = np.zeros((120, 160), dtype=np.uint16)
    cv2.rectangle(frame, (50, 35), (105, 84), 5000, -1)
    frame[10, 10] = 60000
    frame_bytes = frame.astype("<u2").tobytes()
    header = _header(160, 120, pixel_depth=16)

    assert detection.detect_blackpoint_disk(
        frame_bytes, header, blackpoint_percent=10
    ) is None
    disk = detection.detect_blackpoint_disk(
        frame_bytes, header, blackpoint_percent=5
    )
    assert disk is not None
    assert (disk.box_width, disk.box_height) == (56, 50)

    with pytest.raises(ValueError, match="Blackpoint percent"):
        detection.detect_blackpoint_disk(frame_bytes, header, blackpoint_percent=0)


def test_box_strategy_rejects_ambiguous_components_and_unstable_tracks():
    ambiguous = np.zeros((120, 180), dtype=np.uint8)
    cv2.circle(ambiguous, (50, 60), 20, 220, -1)
    cv2.circle(ambiguous, (130, 60), 20, 220, -1)

    assert detection.detect_box_disk(ambiguous.tobytes(), _header(180, 120)) is None

    frame = np.zeros((160, 160), dtype=np.uint8)
    cv2.circle(frame, (80, 80), 20, 220, -1)
    previous = detection.detect_box_disk(frame.tobytes(), _header(160, 160))
    assert previous is not None

    changed_size = np.zeros_like(frame)
    cv2.circle(changed_size, (80, 80), 45, 220, -1)
    assert detection.detect_box_disk(
        changed_size.tobytes(), _header(160, 160), previous=previous
    ) is None

    jumped = np.zeros_like(frame)
    cv2.circle(jumped, (145, 80), 20, 220, -1)
    assert detection.detect_box_disk(
        jumped.tobytes(), _header(160, 160), previous=previous
    ) is None


def test_box_strategy_does_not_retain_noise_only_frames():
    rng = np.random.default_rng(42)
    frame = np.clip(
        50 + rng.normal(0, 3, (120, 160)), 0, 255
    ).astype(np.uint8)
    header = _header(160, 120)

    disks, _, _ = detect_file_frames(
        lambda: iter((frame.tobytes(),)),
        header,
        frame_count=1,
        min_radius=2,
        max_radius=None,
        strategy="box",
    )

    assert disks == [None]


def test_box_strategy_detects_representative_frames_in_sample_recordings():
    testfiles = Path(__file__).resolve().parents[1] / "testfiles"
    for name in ("saturn1.ser", "saturn2.ser"):
        with (testfiles / name).open("rb") as stream:
            header = parse_header(stream.read(HEADER_SIZE))
            sample_indices = sorted({0, header.frame_count // 2, header.frame_count - 1})
            previous = None
            for index in sample_indices:
                stream.seek(HEADER_SIZE + index * header.frame_size)
                disk = detection.detect_box_disk(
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
        disk = detection.detect_box_disk(frame.tobytes(), header, previous=previous)
        assert disk is not None, f"sun1.mp4 frame {index} was not detected"
        assert is_fully_inside_frame(disk, width, height)
        previous = disk
    capture.release()


def test_default_strategy_is_blackpoint_for_new_detection_pipeline(monkeypatch):
    seen = {}

    def fake_detector(*args, **kwargs):
        seen["called"] = True
        return Disk(40, 50, 10)

    monkeypatch.setattr(detection, "detect_blackpoint_disk", fake_detector)

    disks, clipped, strategy = detect_file_frames(
        lambda: iter((b"frame-1", b"frame-2")),
        _header(100, 100),
        frame_count=2,
        min_radius=2,
        max_radius=None,
    )

    assert seen["called"]
    assert strategy == "blackpoint threshold"
    assert len(disks) == 2
    assert clipped == [False, False]


def test_blackpoint_strategy_is_selectable_for_entire_file(monkeypatch):
    monkeypatch.setattr(
        detection,
        "detect_blackpoint_disk",
        lambda *args, **kwargs: Disk(40, 50, 10),
    )

    disks, _, strategy = detect_file_frames(
        lambda: iter((b"frame",)),
        _header(100, 100),
        frame_count=1,
        min_radius=2,
        max_radius=None,
        strategy="blackpoint",
    )

    assert strategy == "blackpoint threshold"
    assert len(disks) == 1
    assert disks[0] is not None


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
