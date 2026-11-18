import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

from planetcropser import detection
from planetcropser.detection import (
    Detection,
    detect_blackpoint_disk,
    detect_file_frames,
    is_fully_inside_frame,
)
from planetcropser.processing import crop_ser_file
from planetcropser.ser import HEADER_SIZE, iter_frame_bytes, parse_header

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _header(
    width,
    height,
    pixel_depth=8,
    little_endian=0,
    frame_count=1,
    color_id=0,
):
    raw = bytearray(HEADER_SIZE)
    raw[:14] = b"LUCAM-RECORDER"
    for offset, value in (
        (18, color_id),
        (22, little_endian),
        (26, width),
        (30, height),
        (34, pixel_depth),
        (38, frame_count),
    ):
        struct.pack_into("<I", raw, offset, value)
    return parse_header(bytes(raw))


def _bayer_mosaic(rgb):
    raw = np.empty(rgb.shape[:2], dtype=rgb.dtype)
    raw[0::2, 0::2] = rgb[0::2, 0::2, 0]
    raw[0::2, 1::2] = rgb[0::2, 1::2, 1]
    raw[1::2, 0::2] = rgb[1::2, 0::2, 1]
    raw[1::2, 1::2] = rgb[1::2, 1::2, 2]
    return raw


def _disk_frame(radius, center=(80, 80), width=160, height=160):
    frame = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(frame, center, radius, 220, -1)
    return frame


def _eclipse_frame(radius=20, center=(80, 80), occluder=None):
    frame = _disk_frame(radius, center)
    if occluder is not None:
        cv2.circle(frame, occluder[0], occluder[1], 0, -1)
    return frame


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


def _read_single_frame(name):
    with (FIXTURES / name).open("rb") as stream:
        header = parse_header(stream.read(HEADER_SIZE))
        frame = next(iter_frame_bytes(stream, header))
    return header, frame


def test_blackpoint_measures_saturn1_frame_one():
    header, frame = _read_single_frame("saturn1_frame1.ser")

    disk = detect_blackpoint_disk(frame, header)

    assert disk is not None
    assert (disk.width, disk.height) == (141, 63)
    assert is_fully_inside_frame(disk, header.width, header.height)


def test_blackpoint_rejects_ambiguous_components_and_size_changes():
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


def test_blackpoint_respects_size_limits():
    frame = np.zeros((160, 160), dtype=np.uint8)
    cv2.circle(frame, (80, 80), 20, 220, -1)
    frame_bytes = frame.tobytes()
    header = _header(160, 160)

    assert detect_blackpoint_disk(frame_bytes, header, min_size=50) is None
    assert detect_blackpoint_disk(frame_bytes, header, max_size=30) is None
    assert detect_blackpoint_disk(frame_bytes, header, min_size=30, max_size=50) is not None


def test_blackpoint_respects_size_change_percent():
    frame = np.zeros((160, 160), dtype=np.uint8)
    cv2.circle(frame, (80, 80), 20, 220, -1)
    previous = detect_blackpoint_disk(frame.tobytes(), _header(160, 160))
    assert previous is not None

    larger = np.zeros_like(frame)
    cv2.circle(larger, (80, 80), 23, 220, -1)
    assert detect_blackpoint_disk(
        larger.tobytes(), _header(160, 160), previous=previous
    ) is not None
    assert detect_blackpoint_disk(
        larger.tobytes(),
        _header(160, 160),
        previous=previous,
        size_change_percent=10,
    ) is None

    much_larger = np.zeros_like(frame)
    cv2.circle(much_larger, (80, 80), 24, 220, -1)
    assert detect_blackpoint_disk(
        much_larger.tobytes(), _header(160, 160), previous=previous
    ) is None
    assert detect_blackpoint_disk(
        much_larger.tobytes(),
        _header(160, 160),
        previous=previous,
        size_change_percent=20,
    ) is not None

    smaller = np.zeros_like(frame)
    cv2.circle(smaller, (80, 80), 15, 220, -1)
    assert detect_blackpoint_disk(
        smaller.tobytes(), _header(160, 160), previous=previous
    ) is None
    assert detect_blackpoint_disk(
        smaller.tobytes(),
        _header(160, 160),
        previous=previous,
        size_change_percent=25,
    ) is not None


@pytest.mark.parametrize("value", [-1, 100, float("nan"), float("inf")])
def test_size_change_percent_is_validated(value):
    frame = np.zeros((160, 160), dtype=np.uint8)
    cv2.circle(frame, (80, 80), 20, 220, -1)

    with pytest.raises(ValueError):
        detect_blackpoint_disk(
            frame.tobytes(), _header(160, 160), size_change_percent=value
        )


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


@pytest.mark.parametrize(
    "name",
    (
        "saturn1_frame1.ser",
        "saturn1_frame2691.ser",
        "saturn1_frame5381.ser",
        "saturn2_frame8916.ser",
    ),
)
def test_blackpoint_detects_single_frame_fixtures(name):
    header, frame = _read_single_frame(name)

    disk = detect_blackpoint_disk(frame, header)

    assert disk is not None
    assert is_fully_inside_frame(disk, header.width, header.height)


def test_blackpoint_detects_sun_fixture_frame():
    frame = cv2.imread(str(FIXTURES / "sun1_frame4.png"), cv2.IMREAD_GRAYSCALE)
    assert frame is not None
    header = _header(frame.shape[1], frame.shape[0])

    disk = detect_blackpoint_disk(frame.tobytes(), header)

    assert disk is not None
    assert is_fully_inside_frame(disk, header.width, header.height)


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


@pytest.mark.parametrize(
    ("pixel_depth", "dtype", "colors"),
    [
        (8, np.uint8, (200, 100, 50)),
        (16, np.uint16, (50000, 25000, 12500)),
    ],
)
def test_detection_debayers_bayer_frames_before_grayscale(
    pixel_depth, dtype, colors
):
    rgb = np.full((8, 8, 3), colors, dtype=dtype)
    bayer = _bayer_mosaic(rgb)
    header = _header(8, 8, pixel_depth=pixel_depth, color_id=8)
    if pixel_depth == 16:
        bayer_bytes = bayer.astype("<u2").tobytes()
    else:
        bayer_bytes = bayer.tobytes()

    gray = detection._gray(bayer_bytes, header)

    bgr = cv2.cvtColor(bayer, detection.BAYER_CODES[8])
    expected = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    np.testing.assert_array_equal(gray, expected)

    bgr_header = _header(8, 8, pixel_depth=pixel_depth, color_id=101)
    if pixel_depth == 16:
        bgr_bytes = bgr.astype("<u2").tobytes()
    else:
        bgr_bytes = bgr.tobytes()
    bgr_gray = detection._gray(bgr_bytes, bgr_header)
    np.testing.assert_array_equal(gray, bgr_gray)


def test_detection_debayers_big_endian_16_bit_bayer_frames():
    rgb = np.full((8, 8, 3), (50000, 25000, 12500), dtype=np.uint16)
    bayer = _bayer_mosaic(rgb)
    big_header = _header(8, 8, pixel_depth=16, little_endian=1, color_id=8)
    little_header = _header(8, 8, pixel_depth=16, little_endian=0, color_id=8)

    big_gray = detection._gray(bayer.astype(">u2").tobytes(), big_header)
    little_gray = detection._gray(
        bayer.astype("<u2").tobytes(), little_header
    )

    assert big_gray.dtype.isnative
    np.testing.assert_array_equal(big_gray, little_gray)


def test_blackpoint_detects_object_in_bayer_frame():
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    cv2.circle(rgb, (32, 32), 10, (230, 0, 0), -1)
    frame = _bayer_mosaic(rgb)
    header = _header(64, 64, color_id=8)

    disk = detect_blackpoint_disk(frame.tobytes(), header)

    assert disk is not None
    assert abs(disk.x - 32) < 1
    assert abs(disk.y - 32) < 1
    assert 18 <= disk.width <= 23
    assert 18 <= disk.height <= 23
    assert is_fully_inside_frame(disk, 64, 64)


def test_detection_logs_specific_drop_reasons(caplog):
    header = _header(160, 160)

    def run(frames, **kwargs):
        caplog.clear()
        detect_file_frames(
            lambda: (frame.tobytes() for frame in frames),
            header,
            frame_count=len(frames),
            **kwargs,
        )
        return caplog.text

    def disk(radius, center=(80, 80)):
        frame = np.zeros((160, 160), dtype=np.uint8)
        cv2.circle(frame, center, radius, 220, -1)
        return frame

    assert "frame has no nonzero pixels" in run(
        [np.zeros((160, 160), dtype=np.uint8)]
    )

    ambiguous = np.zeros((160, 160), dtype=np.uint8)
    cv2.circle(ambiguous, (50, 80), 20, 220, -1)
    cv2.circle(ambiguous, (110, 80), 20, 220, -1)
    assert "two bright components have comparable area" in run([ambiguous])

    block = np.zeros((160, 160), dtype=np.uint8)
    cv2.rectangle(block, (70, 70), (89, 89), 220, -1)
    assert "smaller than the minimum dimension (30 px)" in run(
        [block], min_size=30
    )
    assert "larger than the maximum dimension (5 px)" in run([block], max_size=5)

    assert (
        "detected box size changed from 41 to 49 px (+19.5%, limit ±15%)"
        in run([disk(20), disk(24)])
    )


def test_keep_all_uses_previous_or_first_valid_box_when_no_candidate():
    header = _header(160, 160)
    valid = _disk_frame(20)
    blank = np.zeros_like(valid)
    valid_detection = detect_blackpoint_disk(valid.tobytes(), header)
    assert valid_detection is not None

    def run(frames):
        disks, _ = detect_file_frames(
            lambda: (frame.tobytes() for frame in frames),
            header,
            frame_count=len(frames),
            keep_all=True,
        )
        return disks

    trailing = run([valid, blank])[1]
    assert trailing is not None and trailing.estimated
    assert (trailing.x, trailing.y, trailing.width, trailing.height) == (
        valid_detection.x,
        valid_detection.y,
        valid_detection.width,
        valid_detection.height,
    )

    leading = run([blank, valid])[0]
    assert leading is not None and leading.estimated
    first_valid = run([blank, valid])[1]
    assert first_valid is not None
    assert (leading.x, leading.y, leading.width, leading.height) == (
        first_valid.x,
        first_valid.y,
        first_valid.width,
        first_valid.height,
    )


def test_keep_all_uses_best_candidate_for_below_area_and_ambiguous_frames():
    header = _header(160, 160)
    valid = _disk_frame(20)

    below_area = np.zeros_like(valid)
    cv2.rectangle(below_area, (10, 10), (14, 14), 220, -1)
    cv2.rectangle(below_area, (50, 50), (56, 56), 220, -1)

    ambiguous = np.zeros_like(valid)
    cv2.rectangle(ambiguous, (10, 10), (50, 50), 220, -1)
    cv2.rectangle(ambiguous, (90, 10), (130, 50), 220, -1)

    def run(frame, **kwargs):
        disks, _ = detect_file_frames(
            lambda: (item.tobytes() for item in (valid, frame)),
            header,
            frame_count=2,
            keep_all=True,
            **kwargs,
        )
        return disks[1]

    best_below_area = run(below_area, min_size=20)
    assert best_below_area is not None and best_below_area.estimated
    assert (best_below_area.width, best_below_area.height) == (7, 7)
    assert (best_below_area.x, best_below_area.y) == (53.5, 53.5)

    best_ambiguous = run(ambiguous)
    assert best_ambiguous is not None and best_ambiguous.estimated
    assert (best_ambiguous.width, best_ambiguous.height) == (41, 41)
    assert (best_ambiguous.x, best_ambiguous.y) == (30.5, 30.5)


def test_keep_all_uses_candidate_box_for_small_and_clipped_frames():
    header = _header(160, 160)
    valid = _disk_frame(20)

    small = np.zeros_like(valid)
    cv2.rectangle(small, (70, 70), (89, 89), 220, -1)

    clipped = np.zeros_like(valid)
    cv2.rectangle(clipped, (0, 60), (40, 100), 220, -1)

    def run(frame, **kwargs):
        disks, _ = detect_file_frames(
            lambda: (item.tobytes() for item in (valid, frame)),
            header,
            frame_count=2,
            keep_all=True,
            **kwargs,
        )
        return disks[1]

    small_box = run(small, min_size=30)
    assert small_box is not None and small_box.estimated
    assert (small_box.x, small_box.y, small_box.width, small_box.height) == (
        80.0,
        80.0,
        20.0,
        20.0,
    )

    clipped_box = run(clipped)
    assert clipped_box is not None and clipped_box.estimated and clipped_box.clipped
    assert (clipped_box.x, clipped_box.y, clipped_box.width, clipped_box.height) == (
        20.5,
        80.5,
        41.0,
        41.0,
    )


def test_keep_all_uses_valid_box_size_centered_on_candidate_center():
    header = _header(160, 160)
    valid = _disk_frame(20)
    valid_detection = detect_blackpoint_disk(valid.tobytes(), header)
    assert valid_detection is not None

    too_large = np.zeros_like(valid)
    cv2.rectangle(too_large, (50, 70), (109, 79), 220, -1)
    changed = _disk_frame(30)

    def run(frames, **kwargs):
        disks, _ = detect_file_frames(
            lambda: (frame.tobytes() for frame in frames),
            header,
            frame_count=len(frames),
            keep_all=True,
            **kwargs,
        )
        return disks

    large_box = run([valid, too_large], max_size=50)[1]
    assert large_box is not None and large_box.estimated
    assert (large_box.width, large_box.height) == (
        valid_detection.width,
        valid_detection.height,
    )
    assert (large_box.x, large_box.y) == (80.0, 75.0)

    leading_large_box = run([too_large, valid], max_size=50)[0]
    assert leading_large_box is not None and leading_large_box.estimated
    assert (leading_large_box.width, leading_large_box.height) == (
        valid_detection.width,
        valid_detection.height,
    )
    assert (leading_large_box.x, leading_large_box.y) == (80.0, 75.0)

    changed_box = run([valid, changed])[1]
    assert changed_box is not None and changed_box.estimated
    assert (changed_box.width, changed_box.height) == (
        valid_detection.width,
        valid_detection.height,
    )
    assert (changed_box.x, changed_box.y) == (80.5, 80.5)


def test_keep_all_still_returns_no_detection_when_nothing_is_valid():
    header = _header(160, 160)
    blank = np.zeros((160, 160), dtype=np.uint8)

    disks, _ = detect_file_frames(
        lambda: iter((blank.tobytes(),)),
        header,
        frame_count=1,
        keep_all=True,
    )

    assert disks == [None]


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


def test_eclipse_detects_complete_and_occluded_circles():
    header = _header(160, 160)
    complete = _eclipse_frame(20)
    occluded = _eclipse_frame(20, occluder=((80, 45), 28))

    complete_box = detect_blackpoint_disk(complete.tobytes(), header)
    occluded_box = detect_blackpoint_disk(occluded.tobytes(), header)
    assert complete_box is not None
    assert occluded_box is not None

    complete_attempt = detection.detect_eclipse_circle(
        complete.tobytes(), header, complete_box
    )
    occluded_attempt = detection.detect_eclipse_circle(
        occluded.tobytes(), header, occluded_box
    )

    assert complete_attempt.circle is not None
    assert complete_attempt.circle.arc_degrees >= 350
    assert occluded_attempt.circle is not None
    assert 90 <= occluded_attempt.circle.arc_degrees < 350
    assert abs(complete_attempt.circle.radius - 20) <= 1
    assert abs(occluded_attempt.circle.radius - 20) <= 1


def test_eclipse_detects_a_circle_inside_a_bright_halo():
    header = _header(160, 160)
    frame = np.full((160, 160), 40, dtype=np.uint8)
    cv2.circle(frame, (80, 80), 20, 220, -1)

    box = detect_blackpoint_disk(frame.tobytes(), header, blackpoint_percent=30)
    assert box is not None
    assert not box.clipped

    attempt = detection.detect_eclipse_circle(frame.tobytes(), header, box)

    assert attempt.circle is not None
    assert abs(attempt.circle.radius - 20) <= 1
    assert attempt.circle.arc_degrees >= 350


def test_eclipse_detects_an_occluded_circle_inside_a_bright_halo():
    header = _header(160, 160)
    frame = np.full((160, 160), 40, dtype=np.uint8)
    cv2.circle(frame, (80, 80), 20, 220, -1)
    cv2.circle(frame, (80, 45), 28, 0, -1)

    box = detect_blackpoint_disk(frame.tobytes(), header, blackpoint_percent=30)
    assert box is not None
    assert not box.clipped

    attempt = detection.detect_eclipse_circle(frame.tobytes(), header, box)

    assert attempt.circle is not None
    assert abs(attempt.circle.radius - 20) <= 1
    assert 90 <= attempt.circle.arc_degrees < 350


def _circle_edge_samples(center, radius, columns):
    angles = np.deg2rad(columns)
    points = np.column_stack(
        (
            center[0] + radius * np.cos(angles),
            center[1] + radius * np.sin(angles),
        )
    )
    return detection._EdgeSamples(
        points,
        np.ones(len(columns)),
        np.ones(len(columns)),
        np.asarray(columns),
    )


def test_eclipse_recenters_small_offset_without_second_ransac(monkeypatch):
    candidate = detection._CircleCandidate(
        detection.CircleDetection(100, 100, 20, 5),
        5,
        5,
        0.5,
        0.8,
        (100, 101),
    )
    samples = _circle_edge_samples((100, 100), 20, np.arange(12))

    monkeypatch.setattr(
        detection, "_local_contrast_edges", lambda *args, **kwargs: samples
    )
    monkeypatch.setattr(
        detection,
        "_circle_candidate_from_edges",
        lambda *args, **kwargs: pytest.fail("second RANSAC should not run"),
    )

    refined = detection._refine_selected_candidate(
        np.zeros((200, 200), dtype=np.uint8),
        candidate,
        (0, 0, 199, 199),
        (100, 100),
        50.0,
        min_inside=0.0,
    )

    assert refined.circle.x == 100
    assert refined.circle.y == 100
    assert refined.circle.radius == 20
    assert refined.circle.arc_degrees == 12
    assert refined.inliers == 12
    assert refined.points == 12
    assert refined.residual == pytest.approx(0.0)
    assert refined.contrast == pytest.approx(1.0)


def test_eclipse_large_offset_runs_second_ransac_before_recentered_arc(
    monkeypatch,
):
    candidate = detection._CircleCandidate(
        detection.CircleDetection(100, 100, 20, 5),
        5,
        5,
        0.5,
        0.8,
        (100, 130),
    )
    second = detection._CircleCandidate(
        detection.CircleDetection(102, 100, 20, 9),
        9,
        9,
        0.4,
        0.9,
        (100, 100),
    )
    calls = []

    def second_round(*args, **kwargs):
        calls.append(("second", args[1]))
        return second

    def recentered_edges(gray, center, *args, **kwargs):
        calls.append(("edges", center))
        return _circle_edge_samples(center, 20, np.arange(8))

    monkeypatch.setattr(
        detection, "_circle_candidate_from_edges", second_round
    )
    monkeypatch.setattr(
        detection, "_local_contrast_edges", recentered_edges
    )

    refined = detection._refine_selected_candidate(
        np.zeros((200, 200), dtype=np.uint8),
        candidate,
        (0, 0, 199, 199),
        (100, 100),
        50.0,
        min_inside=0.0,
    )

    assert calls == [("second", (100, 100)), ("edges", (102, 100))]
    assert refined.circle.x == 102
    assert refined.circle.y == 100
    assert refined.circle.radius == 20
    assert refined.circle.arc_degrees == 8
    assert refined.inliers == 8
    assert refined.points == 8


def test_eclipse_large_offset_uses_old_center_when_second_ransac_fails(
    monkeypatch,
):
    candidate = detection._CircleCandidate(
        detection.CircleDetection(100, 100, 20, 5),
        5,
        5,
        0.5,
        0.8,
        (100, 130),
    )
    calls = []

    def failed_second_round(*args, **kwargs):
        calls.append(("second", args[1]))
        return None

    def recentered_edges(gray, center, *args, **kwargs):
        calls.append(("edges", center))
        return _circle_edge_samples(center, 20, np.arange(10))

    monkeypatch.setattr(
        detection, "_circle_candidate_from_edges", failed_second_round
    )
    monkeypatch.setattr(
        detection, "_local_contrast_edges", recentered_edges
    )

    refined = detection._refine_selected_candidate(
        np.zeros((200, 200), dtype=np.uint8),
        candidate,
        (0, 0, 199, 199),
        (100, 100),
        50.0,
        min_inside=0.0,
    )

    assert calls == [("second", (100, 100)), ("edges", (100, 100))]
    assert refined.circle.x == 100
    assert refined.circle.arc_degrees == 10


def test_eclipse_recenter_uses_three_percent_radius_threshold(monkeypatch):
    small = detection._CircleCandidate(
        detection.CircleDetection(100, 100, 100, 5),
        5,
        5,
        0.5,
        0.8,
        (100, 102.9),
    )
    large = detection._CircleCandidate(
        detection.CircleDetection(100, 100, 100, 5),
        5,
        5,
        0.5,
        0.8,
        (100, 103.1),
    )
    second = detection._CircleCandidate(
        detection.CircleDetection(100, 100, 100, 7),
        7,
        7,
        0.4,
        0.9,
        (100, 100),
    )
    calls = []

    def second_round(*args, **kwargs):
        calls.append(args[1])
        return second

    monkeypatch.setattr(
        detection, "_circle_candidate_from_edges", second_round
    )
    monkeypatch.setattr(
        detection,
        "_local_contrast_edges",
        lambda gray, center, *args, **kwargs: _circle_edge_samples(
            center, 100, np.arange(6)
        ),
    )

    small_refined = detection._refine_selected_candidate(
        np.zeros((300, 300), dtype=np.uint8),
        small,
        (0, 0, 299, 299),
        (100, 100),
        200.0,
        min_inside=0.0,
    )
    large_refined = detection._refine_selected_candidate(
        np.zeros((300, 300), dtype=np.uint8),
        large,
        (0, 0, 299, 299),
        (100, 100),
        200.0,
        min_inside=0.0,
    )

    assert calls == [(100, 100)]
    assert small_refined.circle.arc_degrees == 6
    assert large_refined.circle.arc_degrees == 6


def test_eclipse_recenter_failure_keeps_selected_candidate(monkeypatch):
    candidate = detection._CircleCandidate(
        detection.CircleDetection(100, 100, 20, 5),
        5,
        5,
        0.5,
        0.8,
        (100, 101),
    )

    monkeypatch.setattr(
        detection, "_local_contrast_edges", lambda *args, **kwargs: None
    )

    refined = detection._refine_selected_candidate(
        np.zeros((200, 200), dtype=np.uint8),
        candidate,
        (0, 0, 199, 199),
        (100, 100),
        50.0,
        min_inside=0.0,
    )

    assert refined is candidate


def test_eclipse_recenter_skips_candidates_without_a_sampling_center(
    monkeypatch,
):
    candidate = detection._CircleCandidate(
        detection.CircleDetection(100, 100, 20, 5),
        5,
        5,
        0.5,
        0.8,
    )

    monkeypatch.setattr(
        detection,
        "_circle_candidate_from_edges",
        lambda *args, **kwargs: pytest.fail("second RANSAC should not run"),
    )
    monkeypatch.setattr(
        detection,
        "_local_contrast_edges",
        lambda *args, **kwargs: pytest.fail("edge detection should not run"),
    )

    refined = detection._refine_selected_candidate(
        np.zeros((200, 200), dtype=np.uint8),
        candidate,
        (0, 0, 199, 199),
        (100, 100),
        50.0,
        min_inside=0.0,
    )

    assert refined is candidate


def test_eclipse_arc_bridges_every_one_degree_gap():
    samples = detection._EdgeSamples(
        points=np.zeros((4, 2)),
        scores=np.ones(4),
        contrasts=np.ones(4),
        columns=np.array([10, 12, 14, 17]),
    )

    assert detection._edge_arc_degrees(samples, np.ones(4, dtype=bool)) == 6.0


def test_eclipse_arc_does_not_bridge_larger_gaps_or_duplicate_columns():
    samples = detection._EdgeSamples(
        points=np.zeros((4, 2)),
        scores=np.ones(4),
        contrasts=np.ones(4),
        columns=np.array([10, 13, 13, 20]),
    )

    assert detection._edge_arc_degrees(samples, np.ones(4, dtype=bool)) == 3.0


def test_eclipse_arc_ignores_non_inliers_and_bridges_wrap_around():
    samples = detection._EdgeSamples(
        points=np.zeros((5, 2)),
        scores=np.ones(5),
        contrasts=np.ones(5),
        columns=np.array([358, 0, 2, 100, 200]),
    )
    inliers = np.array([True, True, True, False, False])

    assert detection._edge_arc_degrees(samples, inliers) == 5.0
    assert detection._edge_arc_degrees(samples, np.zeros(5, dtype=bool)) == 0.0


def test_eclipse_arc_counts_a_complete_circle():
    samples = detection._EdgeSamples(
        points=np.zeros((360, 2)),
        scores=np.ones(360),
        contrasts=np.ones(360),
        columns=np.arange(360),
    )

    assert detection._edge_arc_degrees(
        samples, np.ones(360, dtype=bool)
    ) == 360.0


def test_eclipse_evidence_bounds_expand_by_two_pixels_and_clamp():
    assert detection._expand_box_bounds((10, 20, 30, 40), 100, 100) == (
        8,
        18,
        32,
        42,
    )
    assert detection._expand_box_bounds((0, 0, 99, 99), 100, 100) == (
        0,
        0,
        99,
        99,
    )
    assert detection._expand_box_bounds((1, 1, 98, 98), 100, 100) == (
        0,
        0,
        99,
        99,
    )


def test_eclipse_uses_limb_evidence_just_outside_the_detected_box():
    header = _header(160, 160)
    frame = _eclipse_frame(30)
    box = Detection(80.0, 80.0, 57.0, 57.0)

    attempt = detection.detect_eclipse_circle(frame.tobytes(), header, box)

    assert attempt.circle is not None
    assert abs(attempt.circle.radius - 30) <= 1
    assert attempt.circle.arc_degrees >= 350


def test_eclipse_edge_filter_rejects_a_dark_high_contrast_candidate():
    frame = np.zeros((20, 120), dtype=np.uint8)
    frame[:, 50:60] = 20
    frame[:, 80:90] = 100
    frame[:, 90:] = 90

    unfiltered = detection._local_contrast_edges(
        frame,
        (0.0, 0.0),
        (0, 0, 119, 19),
        2.0,
        110.0,
        min_inside=0.0,
        angles=np.array([0.0]),
    )
    filtered = detection._local_contrast_edges(
        frame,
        (0.0, 0.0),
        (0, 0, 119, 19),
        2.0,
        110.0,
        min_inside=50.0,
        angles=np.array([0.0]),
    )

    assert unfiltered is not None
    assert filtered is not None
    assert abs(unfiltered.points[0, 0] - 60.0) <= 1.0
    assert abs(filtered.points[0, 0] - 90.0) <= 1.0
    assert unfiltered.scores[0] > filtered.scores[0]


def test_eclipse_edge_filter_does_not_fall_back_to_dark_candidates():
    frame = np.zeros((20, 120), dtype=np.uint8)
    frame[:, 50:60] = 20

    edges = detection._local_contrast_edges(
        frame,
        (0.0, 0.0),
        (0, 0, 119, 19),
        2.0,
        110.0,
        min_inside=50.0,
        angles=np.array([0.0]),
    )

    assert edges is None


def test_eclipse_edge_filter_uses_box_p95_brightness(monkeypatch):
    header = _header(160, 160)
    frame = np.zeros((160, 160), dtype=np.uint8)
    cv2.rectangle(frame, (50, 50), (110, 110), 200, -1)
    box = detect_blackpoint_disk(frame.tobytes(), header)
    assert box is not None

    observed: list[float] = []

    def record_min_inside(*args, **kwargs):
        observed.append(kwargs["min_inside"])
        return None

    monkeypatch.setattr(detection, "_local_contrast_edges", record_min_inside)

    attempt = detection.detect_eclipse_circle(frame.tobytes(), header, box)

    assert attempt.circle is None
    assert observed
    assert all(value == pytest.approx(100.0) for value in observed)


def test_eclipse_circle_detection_does_not_use_hough(monkeypatch):
    header = _header(160, 160)
    frame = _eclipse_frame(20)
    box = detect_blackpoint_disk(frame.tobytes(), header)
    assert box is not None

    def fail(*args, **kwargs):
        raise AssertionError("Hough circle detection must not be used")

    monkeypatch.setattr(detection.cv2, "HoughCircles", fail)

    attempt = detection.detect_eclipse_circle(frame.tobytes(), header, box)

    assert attempt.circle is not None
    assert abs(attempt.circle.radius - 20) <= 1


def test_eclipse_detects_the_same_circle_for_16_bit_pixels():
    header8 = _header(160, 160)
    header16 = _header(160, 160, pixel_depth=16)
    frame8 = _eclipse_frame(20)
    frame16 = frame8.astype("<u2") * 257

    box8 = detect_blackpoint_disk(frame8.tobytes(), header8)
    box16 = detect_blackpoint_disk(frame16.tobytes(), header16)
    assert box8 is not None
    assert box16 is not None

    circle8 = detection.detect_eclipse_circle(frame8.tobytes(), header8, box8)
    circle16 = detection.detect_eclipse_circle(frame16.tobytes(), header16, box16)

    assert circle8.circle is not None
    assert circle16.circle is not None
    assert abs(circle8.circle.x - circle16.circle.x) <= 0.5
    assert abs(circle8.circle.y - circle16.circle.y) <= 0.5
    assert abs(circle8.circle.radius - circle16.circle.radius) <= 0.5


def test_eclipse_rejects_a_circle_radius_change():
    header = _header(160, 160)
    previous_frame = _eclipse_frame(20)
    changed_frame = _eclipse_frame(24)
    previous_box = detect_blackpoint_disk(previous_frame.tobytes(), header)
    changed_box = detect_blackpoint_disk(changed_frame.tobytes(), header)
    assert previous_box is not None
    assert changed_box is not None
    previous = detection.detect_eclipse_circle(
        previous_frame.tobytes(), header, previous_box
    )
    assert previous.circle is not None

    attempt = detection.detect_eclipse_circle(
        changed_frame.tobytes(),
        header,
        changed_box,
        previous.circle,
        size_change_percent=10,
    )

    assert attempt.circle is None
    assert attempt.radius_rejected
    assert attempt.fitted is not None
    assert "circle radius changed" in (attempt.reason or "")


def test_eclipse_candidate_ranking_uses_contrast_without_a_center_prior():
    previous = detection.CircleDetection(80, 80, 20, 360)
    nearby = detection._CircleCandidate(
        detection.CircleDetection(81, 80, 19.5, 360),
        30,
        40,
        0.5,
        0.40,
    )
    far_center = detection._CircleCandidate(
        detection.CircleDetection(70, 80, 20.1, 360),
        30,
        40,
        0.5,
        0.45,
    )
    far_radius = detection._CircleCandidate(
        detection.CircleDetection(81, 80, 22, 360),
        30,
        40,
        0.5,
        0.45,
    )

    chosen = detection._select_circle_candidate(
        [far_center, far_radius, nearby], previous, 15.0
    )

    assert chosen is far_center


def test_eclipse_candidate_ranking_prefers_an_in_window_radius_as_a_tie_breaker():
    previous = detection.CircleDetection(80, 80, 20, 360)
    nearby = detection._CircleCandidate(
        detection.CircleDetection(81, 80, 19.5, 360),
        30,
        40,
        0.5,
        0.45,
    )
    far_radius = detection._CircleCandidate(
        detection.CircleDetection(81, 80, 22, 360),
        30,
        40,
        0.5,
        0.45,
    )

    chosen = detection._select_circle_candidate(
        [far_radius, nearby], previous, 15.0
    )

    assert chosen is nearby


def test_eclipse_candidate_ranking_keeps_a_far_circle_for_radius_rejection():
    previous = detection.CircleDetection(80, 80, 20, 360)
    far = detection._CircleCandidate(
        detection.CircleDetection(80, 80, 24, 360),
        30,
        40,
        0.5,
        0.40,
    )

    chosen = detection._select_circle_candidate([far], previous, 10.0)

    assert chosen is far


def test_eclipse_candidate_ranking_prefers_arc_support_at_similar_contrast():
    complete = detection._CircleCandidate(
        detection.CircleDetection(80, 80, 20, 360),
        30,
        40,
        0.5,
        0.88,
    )
    partial = detection._CircleCandidate(
        detection.CircleDetection(80, 80, 20, 180),
        30,
        40,
        0.5,
        0.90,
    )

    chosen = detection._select_circle_candidate(
        [partial, complete], None, 15.0, expected_radius=20.0
    )

    assert chosen is complete


def test_eclipse_candidate_ranking_penalizes_a_distant_radius():
    near = detection._CircleCandidate(
        detection.CircleDetection(80, 80, 20, 360),
        30,
        40,
        0.5,
        0.40,
    )
    far = detection._CircleCandidate(
        detection.CircleDetection(80, 80, 24, 360),
        30,
        40,
        0.5,
        0.45,
    )

    chosen = detection._select_circle_candidate(
        [far, near], None, 15.0, expected_radius=20.0
    )

    assert chosen is near


def test_eclipse_radius_prior_uses_previous_radius_not_box_size(monkeypatch):
    header = _header(160, 160)
    frame = _eclipse_frame(20)
    previous = detection.CircleDetection(80, 80, 20, 180)
    box = Detection(80, 80, 30, 30)
    true_candidate = detection._CircleCandidate(
        detection.CircleDetection(80, 80, 20, 180),
        20,
        20,
        0.5,
        0.88,
    )
    biased_candidate = detection._CircleCandidate(
        detection.CircleDetection(80, 80, 17.5, 180),
        20,
        20,
        0.5,
        0.90,
    )
    candidates = iter((true_candidate, biased_candidate))

    monkeypatch.setattr(
        detection, "_local_contrast_edges", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        detection,
        "_circle_candidate_from_edges",
        lambda *args, **kwargs: next(candidates, None),
    )

    attempt = detection.detect_eclipse_circle(
        frame.tobytes(), header, box, previous, previous_box=box
    )

    assert attempt.circle is true_candidate.circle


def test_eclipse_center_candidates_follow_the_previous_box_position():
    previous_box = Detection(80, 80, 40, 40)
    previous = detection.CircleDetection(70, 80, 20, 360)
    box = Detection(100, 100, 60, 60)

    centers, _ = detection._eclipse_center_candidates(
        box, previous, previous_box
    )

    assert centers[0] == pytest.approx((85.0, 100.0))
    assert detection._eclipse_center_candidates(box, None, None)[0][0] == (
        box.x,
        box.y,
    )


def test_eclipse_allows_an_arc_increase_relative_to_the_previous_arc():
    previous = detection.CircleDetection(80, 80, 20, 182)
    circle = detection.CircleDetection(80, 80, 20, 209)

    attempt = detection._circle_attempt_from_circle(circle, previous, 15.0)

    assert attempt.circle is circle
    assert not attempt.arc_change_rejected


def test_eclipse_rejects_an_arc_increase_above_the_previous_arc_percent():
    previous = detection.CircleDetection(80, 80, 20, 182)
    circle = detection.CircleDetection(80, 80, 20, 213)

    attempt = detection._circle_attempt_from_circle(circle, previous, 15.0)

    assert attempt.circle is None
    assert attempt.arc_change_rejected
    assert attempt.fitted is circle


def test_detect_file_frames_collects_eclipse_diagnostics():
    header = _header(160, 160)
    frame = _eclipse_frame(20)
    diagnostics = []

    disks, _ = detect_file_frames(
        lambda: iter((frame.tobytes(),)),
        header,
        frame_count=1,
        eclipse=True,
        eclipse_diagnostics=diagnostics,
    )

    assert len(diagnostics) == 1
    accepted = diagnostics[0]
    assert accepted.status == "accepted"
    assert disks[0] is not None
    assert accepted.radius == pytest.approx(disks[0].width / 2.0)
    assert accepted.arc_degrees == pytest.approx(360.0)
    assert accepted.contrast is not None
    assert accepted.residual is not None
    assert accepted.inliers is not None
    assert accepted.points is not None


def test_detect_file_frames_leaves_diagnostics_empty_without_eclipse():
    header = _header(160, 160)
    frame = _eclipse_frame(20)
    diagnostics = []

    detect_file_frames(
        lambda: iter((frame.tobytes(),)),
        header,
        frame_count=1,
        eclipse=False,
        eclipse_diagnostics=diagnostics,
    )

    assert diagnostics == []


def test_eclipse_rejects_a_large_visible_arc_change():
    header = _header(160, 160)
    complete = _eclipse_frame(20)
    occluded = _eclipse_frame(20, occluder=((80, 45), 28))
    complete_box = detect_blackpoint_disk(complete.tobytes(), header)
    occluded_box = detect_blackpoint_disk(occluded.tobytes(), header)
    assert complete_box is not None
    assert occluded_box is not None
    previous = detection.detect_eclipse_circle(
        complete.tobytes(), header, complete_box
    )
    assert previous.circle is not None

    attempt = detection.detect_eclipse_circle(
        occluded.tobytes(),
        header,
        occluded_box,
        previous.circle,
        previous_box=complete_box,
        size_change_percent=15.0,
    )

    assert attempt.circle is None
    assert attempt.arc_change_rejected
    assert attempt.fitted is not None
    assert "visible arc changed" in (attempt.reason or "")


def test_eclipse_reacquires_a_new_radius_after_a_consistent_frame(monkeypatch):
    header = _header(160, 160)
    frames = [b"frame-1", b"frame-2", b"frame-3"]
    monkeypatch.setattr(
        detection,
        "detect_blackpoint_disk",
        lambda *args, **kwargs: Detection(80, 80, 40, 40),
    )
    attempts = iter(
        (
            detection._CircleAttempt(
                circle=detection.CircleDetection(80, 80, 20, 360)
            ),
            detection._CircleAttempt(
                fitted=detection.CircleDetection(80, 80, 30, 300),
                radius_rejected=True,
                reason="circle radius changed",
            ),
            detection._CircleAttempt(
                fitted=detection.CircleDetection(80, 80, 30.5, 300),
                radius_rejected=True,
                reason="circle radius changed",
            ),
        )
    )
    monkeypatch.setattr(
        detection,
        "detect_eclipse_circle",
        lambda *args, **kwargs: next(attempts),
    )

    disks, _ = detect_file_frames(
        lambda: iter(frames),
        header,
        frame_count=len(frames),
        eclipse=True,
    )

    assert disks[0] is not None
    assert disks[0].width == pytest.approx(40.0)
    assert disks[1] is None
    assert disks[2] is not None
    assert disks[2].width == pytest.approx(61.0)


def test_eclipse_does_not_reacquire_when_arc_change_exceeds_previous_arc(
    monkeypatch,
):
    header = _header(160, 160)
    frames = [b"frame-1", b"frame-2", b"frame-3"]
    monkeypatch.setattr(
        detection,
        "detect_blackpoint_disk",
        lambda *args, **kwargs: Detection(80, 80, 40, 40),
    )
    attempts = iter(
        (
            detection._CircleAttempt(
                circle=detection.CircleDetection(80, 80, 20, 360)
            ),
            detection._CircleAttempt(
                fitted=detection.CircleDetection(80, 80, 30, 100),
                radius_rejected=True,
                reason="circle radius changed",
            ),
            detection._CircleAttempt(
                fitted=detection.CircleDetection(80, 80, 30.5, 117),
                radius_rejected=True,
                reason="circle radius changed",
            ),
        )
    )
    monkeypatch.setattr(
        detection,
        "detect_eclipse_circle",
        lambda *args, **kwargs: next(attempts),
    )

    disks, _ = detect_file_frames(
        lambda: iter(frames),
        header,
        frame_count=len(frames),
        eclipse=True,
    )

    assert disks[0] is not None
    assert disks[1] is None
    assert disks[2] is None


def test_eclipse_does_not_reacquire_an_inconsistent_radius(monkeypatch):
    header = _header(160, 160)
    frames = [b"frame-1", b"frame-2", b"frame-3"]
    monkeypatch.setattr(
        detection,
        "detect_blackpoint_disk",
        lambda *args, **kwargs: Detection(80, 80, 40, 40),
    )
    attempts = iter(
        (
            detection._CircleAttempt(
                circle=detection.CircleDetection(80, 80, 20, 360)
            ),
            detection._CircleAttempt(
                fitted=detection.CircleDetection(80, 80, 30, 300),
                radius_rejected=True,
                reason="circle radius changed",
            ),
            detection._CircleAttempt(
                fitted=detection.CircleDetection(80, 80, 40, 300),
                radius_rejected=True,
                reason="circle radius changed",
            ),
        )
    )
    monkeypatch.setattr(
        detection,
        "detect_eclipse_circle",
        lambda *args, **kwargs: next(attempts),
    )

    disks, _ = detect_file_frames(
        lambda: iter(frames),
        header,
        frame_count=len(frames),
        eclipse=True,
    )

    assert disks[0] is not None
    assert disks[1] is None
    assert disks[2] is None


def test_eclipse_first_eligible_frame_without_a_circle_is_fatal(monkeypatch):
    header = _header(160, 160)
    frames = [_eclipse_frame(20), _eclipse_frame(20)]
    monkeypatch.setattr(
        detection,
        "detect_blackpoint_disk",
        lambda *args, **kwargs: Detection(80, 80, 40, 40),
    )
    monkeypatch.setattr(
        detection,
        "detect_eclipse_circle",
        lambda *args, **kwargs: detection._CircleAttempt(
            reason="no circular limb was found in the detected box"
        ),
    )

    with pytest.raises(ValueError, match="No circle detected in the first SER frame"):
        detect_file_frames(
            lambda: (frame.tobytes() for frame in frames),
            header,
            frame_count=len(frames),
            eclipse=True,
            keep_all=True,
            frame_label="SER",
        )


def test_eclipse_keep_all_uses_previous_circle_for_circle_failures(monkeypatch):
    header = _header(160, 160)
    frames = [b"frame-1", b"frame-2", b"frame-3", b"frame-4"]
    monkeypatch.setattr(
        detection,
        "detect_blackpoint_disk",
        lambda *args, **kwargs: Detection(80, 80, 40, 40),
    )
    attempts = iter(
        (
            detection._CircleAttempt(
                circle=detection.CircleDetection(80, 80, 20, 360)
            ),
            detection._CircleAttempt(
                fitted=detection.CircleDetection(80, 80, 30, 360),
                radius_rejected=True,
                reason="circle radius changed",
            ),
            detection._CircleAttempt(
                fitted=detection.CircleDetection(70, 80, 10, 45),
                arc_rejected=True,
                reason="detected circle has only 45° of visible arc",
            ),
            detection._CircleAttempt(reason="no circular limb was found"),
        )
    )
    monkeypatch.setattr(
        detection,
        "detect_eclipse_circle",
        lambda *args, **kwargs: next(attempts),
    )

    disks, _ = detect_file_frames(
        lambda: iter(frames),
        header,
        frame_count=len(frames),
        eclipse=True,
        keep_all=True,
    )

    assert disks[0] is not None and not disks[0].estimated
    assert (disks[0].x, disks[0].y, disks[0].width) == (80, 80, 40)
    assert disks[1] is not None and disks[1].estimated
    assert (disks[1].x, disks[1].y, disks[1].width) == (80, 80, 40)
    assert disks[2] is not None and disks[2].estimated
    assert (disks[2].x, disks[2].y, disks[2].width) == (70, 80, 20)
    assert disks[3] is not None and disks[3].estimated
    assert (disks[3].x, disks[3].y, disks[3].width) == (80, 80, 40)


def test_eclipse_drops_circle_failures_without_keep_all(monkeypatch):
    header = _header(160, 160)
    frames = [b"frame-1", b"frame-2", b"frame-3"]
    monkeypatch.setattr(
        detection,
        "detect_blackpoint_disk",
        lambda *args, **kwargs: Detection(80, 80, 40, 40),
    )
    attempts = iter(
        (
            detection._CircleAttempt(
                circle=detection.CircleDetection(80, 80, 20, 360)
            ),
            detection._CircleAttempt(
                fitted=detection.CircleDetection(80, 80, 30, 360),
                radius_rejected=True,
                reason="circle radius changed",
            ),
            detection._CircleAttempt(reason="no circular limb was found"),
        )
    )
    monkeypatch.setattr(
        detection,
        "detect_eclipse_circle",
        lambda *args, **kwargs: next(attempts),
    )

    disks, _ = detect_file_frames(
        lambda: iter(frames),
        header,
        frame_count=len(frames),
        eclipse=True,
    )

    assert disks[0] is not None
    assert disks[1] is None
    assert disks[2] is None


def test_eclipse_crop_writes_a_square_ser(tmp_path):
    frames = [
        _eclipse_frame(20, occluder=((80, 45), 28)),
        _eclipse_frame(20, occluder=((80, 45), 28)),
    ]
    source = tmp_path / "eclipse.ser"
    output = tmp_path / "eclipse-cropped.ser"
    source.write_bytes(
        _header(160, 160, frame_count=len(frames)).raw
        + b"".join(frame.tobytes() for frame in frames)
    )

    dimensions = crop_ser_file(source, output, eclipse=True, margin=0.0)

    output_header = parse_header(output.read_bytes()[:HEADER_SIZE])
    assert output_header.frame_count == len(frames)
    assert dimensions[0] == dimensions[1]
    assert (output_header.width, output_header.height) == dimensions
    assert dimensions[0] >= 40
