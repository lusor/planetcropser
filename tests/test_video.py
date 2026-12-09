import os
import struct

import cv2
import numpy as np
import pytest

from planetcropser import detection, video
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
    assert (header.color_id, header.pixel_depth, header.little_endian) == (101, 8, 0)
    assert int(first_frame[center_y, center_x].mean()) > 200
    assert timestamps[0] > 0
    assert timestamps[1] - timestamps[0] == 2_000_000
    assert "Dropping video frame 2" in caplog.text


def test_video_output_preserves_source_permissions(tmp_path):
    source = tmp_path / "saturn.avi"
    output = tmp_path / "saturn-cropped.ser"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (240, 160))
    if not writer.isOpened():
        pytest.skip("OpenCV MJPEG AVI writer is unavailable")
    frame = np.zeros((160, 240, 3), dtype=np.uint8)
    cv2.circle(frame, (120, 80), 18, (230, 230, 230), -1)
    writer.write(frame)
    writer.release()
    probe = cv2.VideoCapture(str(source))
    readable = probe.isOpened() and probe.read()[0]
    probe.release()
    if not readable:
        pytest.skip("OpenCV cannot decode AVI in this environment")
    source.chmod(0o640)

    crop_video_file(source, output, margin=1.0)

    assert output.stat().st_mode & 0o777 == 0o640


def test_video_keep_all_retains_unrecognized_frames(tmp_path, caplog):
    source = tmp_path / "keep-all.avi"
    output = tmp_path / "keep-all.ser"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (240, 160))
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
        pytest.skip("OpenCV cannot decode AVI in this environment")

    crop_video_file(source, output, margin=1.0, keep_all=True)

    result = output.read_bytes()
    header = parse_header(result[:HEADER_SIZE])
    timestamp_offset = HEADER_SIZE + header.frame_size * header.frame_count
    timestamps = struct.unpack_from("<3Q", result, timestamp_offset)
    assert header.frame_count == 3
    assert timestamps[1] - timestamps[0] == 1_000_000
    assert timestamps[2] - timestamps[1] == 1_000_000
    assert "Keeping video frame 2: frame has no nonzero pixels" in caplog.text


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
    assert "Dropping video frame 2: detected box is clipped" in caplog.text


def test_zero_margin_video_centers_each_frame_on_its_own_detection(tmp_path):
    source = tmp_path / "moving.avi"
    output = tmp_path / "moving.ser"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (200, 120))
    if not writer.isOpened():
        pytest.skip("OpenCV MJPEG AVI writer is unavailable")
    for left, width in ((40, 80), (80, 60)):
        frame = np.zeros((120, 200, 3), dtype=np.uint8)
        cv2.rectangle(frame, (left, 40), (left + width - 1, 79), (230, 230, 230), -1)
        writer.write(frame)
    writer.release()

    dimensions = crop_video_file(source, output, margin=0, size_change_percent=30)

    result = output.read_bytes()
    header = parse_header(result[:HEADER_SIZE])
    assert (header.width, header.height, header.frame_count) == (*dimensions, 2)
    for index in range(header.frame_count):
        offset = HEADER_SIZE + index * header.frame_size
        frame = decode_frame(result[offset : offset + header.frame_size], header)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = gray > gray.max() * 0.1
        _, xs = np.nonzero(mask)
        assert abs((xs.min() + xs.max()) / 2 - (dimensions[0] - 1) / 2) <= 1
    assert xs.min() > 0
    assert xs.max() < dimensions[0] - 1


def test_video_raises_clear_error_when_no_frames_are_detected(tmp_path):
    source = tmp_path / "empty.avi"
    output = tmp_path / "empty.ser"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (80, 80))
    if not writer.isOpened():
        pytest.skip("OpenCV MJPEG AVI writer is unavailable")
    for _ in range(2):
        writer.write(np.zeros((80, 80, 3), dtype=np.uint8))
    writer.release()

    with pytest.raises(ValueError, match="No target detected in any frame"):
        crop_video_file(source, output, margin=0)

    assert not output.exists()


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


def test_unsupported_source_codec_probe_is_quiet_and_falls_back(
    tmp_path, monkeypatch, capfd
):
    source_fourcc = "hevc"

    class FakeWriter:
        def __init__(self, path, fourcc, fps, size, is_color):
            self.fourcc = fourcc
            self.opened = fourcc == cv2.VideoWriter_fourcc(*"mp4v")
            if not self.opened:
                os.write(2, b"OpenCV: noisy encoder failure\n")

        def isOpened(self):
            return self.opened

        def release(self):
            pass

    monkeypatch.setattr(video.cv2, "VideoWriter", FakeWriter)

    writer = video._open_video_writer(
        tmp_path / "output.mp4", 10, (20, 20), source_fourcc, True
    )

    assert writer.isOpened()
    assert writer.fourcc == cv2.VideoWriter_fourcc(*"mp4v")
    assert capfd.readouterr().err == ""


@pytest.mark.parametrize(("suffix", "codec"), [(".avi", "MJPG"), (".mp4", "mp4v")])
def test_video_source_format_writes_readable_video_with_source_fps(
    tmp_path, suffix, codec
):
    source = tmp_path / f"saturn{suffix}"
    output = tmp_path / f"saturn-cropped{suffix}"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*codec), 10, (240, 160))
    if not writer.isOpened():
        pytest.skip(f"OpenCV {codec} writer is unavailable")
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

    dimensions = crop_video_file(source, output, margin=1.0, source_format=True)

    result = cv2.VideoCapture(str(output))
    try:
        assert result.isOpened()
        assert result.get(cv2.CAP_PROP_FRAME_WIDTH) == dimensions[0]
        assert result.get(cv2.CAP_PROP_FRAME_HEIGHT) == dimensions[1]
        assert result.get(cv2.CAP_PROP_FPS) == pytest.approx(10.0)
        frame_count = 0
        while result.read()[0]:
            frame_count += 1
        assert frame_count == 2
    finally:
        result.release()
    assert output.suffix == source.suffix


def test_video_square_crop_uses_the_larger_dimension_for_both_axes(tmp_path):
    source = tmp_path / "rectangle.avi"
    output = tmp_path / "rectangle.ser"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    if not writer.isOpened():
        pytest.skip("OpenCV MJPEG AVI writer is unavailable")
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    cv2.rectangle(frame, (50, 50), (109, 69), (230, 230, 230), -1)
    writer.write(frame)
    writer.release()

    dimensions = crop_video_file(source, output, margin=0.5, square=True)

    output_header = parse_header(output.read_bytes()[:HEADER_SIZE])
    assert dimensions[0] == dimensions[1]
    assert (output_header.width, output_header.height) == dimensions


@pytest.mark.parametrize("margin", [float("nan"), float("inf"), -0.1])
def test_video_rejects_invalid_margin(tmp_path, margin):
    with pytest.raises(ValueError, match="Margin"):
        crop_video_file(
            tmp_path / "missing.avi", tmp_path / "output.ser", margin=margin
        )


def test_video_handles_non_finite_frame_count_metadata(tmp_path, monkeypatch):
    frames = []
    for _ in range(2):
        frame = np.zeros((80, 120, 3), dtype=np.uint8)
        cv2.rectangle(frame, (30, 25), (79, 54), (230, 230, 230), -1)
        frames.append(frame)

    class FakeCapture:
        def __init__(self):
            self.frames = iter(frames)

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_FPS:
                return 10.0
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return float("nan")
            return 0

        def read(self):
            try:
                return True, next(self.frames)
            except StopIteration:
                return False, None

        def release(self):
            pass

    monkeypatch.setattr(video, "_capture", lambda path: FakeCapture())
    source = tmp_path / "input.avi"
    source.write_bytes(b"source")
    output = tmp_path / "output.ser"

    dimensions = video.crop_video_file(source, output, margin=0)

    header = parse_header(output.read_bytes()[:HEADER_SIZE])
    assert dimensions == (50, 30)
    assert header.frame_count == 2


def test_video_eclipse_crop_uses_the_circular_limb(tmp_path):
    source = tmp_path / "eclipse.avi"
    output = tmp_path / "eclipse.ser"
    writer = cv2.VideoWriter(
        str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 160)
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MJPEG AVI writer is unavailable")
    for index in range(2):
        frame = np.zeros((160, 160, 3), dtype=np.uint8)
        cv2.circle(frame, (80, 80), 20, (230, 230, 230), -1)
        cv2.circle(frame, (80, 45), 28, (0, 0, 0), -1)
        writer.write(frame)
    writer.release()
    probe = cv2.VideoCapture(str(source))
    readable = probe.isOpened() and probe.read()[0]
    probe.release()
    if not readable:
        pytest.skip("OpenCV cannot decode AVI in this environment")

    result = crop_video_file(
        source, output, eclipse=True, margin=0.0, return_stats=True
    )

    output_header = parse_header(output.read_bytes()[:HEADER_SIZE])
    assert output_header.frame_count == 2
    assert result.width == result.height
    assert (output_header.width, output_header.height) == (result.width, result.height)
    assert result.width >= 40
    assert result.eclipse_frames is not None
    assert result.eclipse_frames[0].status == "accepted"
    assert result.eclipse_frames[0].contrast is not None


def _fake_capture_factory(frames):
    class FakeCapture:
        def __init__(self):
            self.frames = iter(frames)

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_FPS:
                return 10.0
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return float(len(frames))
            return 0

        def read(self):
            try:
                return True, next(self.frames).copy()
            except StopIteration:
                return False, None

        def release(self):
            pass

    return lambda path: FakeCapture()


def _read_ser_video_frames(path):
    data = path.read_bytes()
    header = parse_header(data[:HEADER_SIZE])
    frames = np.frombuffer(
        data[HEADER_SIZE:HEADER_SIZE + header.frame_size * header.frame_count],
        dtype=np.uint8,
    ).reshape(
        (header.frame_count, header.height, header.width, header.channels)
    )
    return header, frames


def test_video_stretch_uses_one_global_scale_across_written_frames(
    tmp_path, monkeypatch
):
    frames = []
    for value in (100, 200):
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        frame[2, 2] = (value, value, value)
        frames.append(frame)
    monkeypatch.setattr(video, "_capture", _fake_capture_factory(frames))
    monkeypatch.setattr(
        video,
        "_detect_frames",
        lambda *args, **kwargs: [Detection(2, 2, 2, 2), Detection(2, 2, 2, 2)],
    )
    source = tmp_path / "input.avi"
    source.write_bytes(b"source")
    output = tmp_path / "output.ser"

    crop_video_file(source, output, margin=0, stretch_percent=100)

    _, rendered = _read_ser_video_frames(output)
    assert rendered[0].max() in (127, 128)
    assert rendered[1].max() == 255


def test_video_source_format_applies_adjustment(tmp_path, monkeypatch):
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    frame[2, 2] = (100, 200, 40)
    written = []

    class FakeWriter:
        def write(self, image):
            written.append(image.copy())

        def release(self):
            pass

    monkeypatch.setattr(video, "_capture", _fake_capture_factory([frame]))
    monkeypatch.setattr(
        video,
        "_detect_frames",
        lambda *args, **kwargs: [Detection(2, 2, 2, 2)],
    )
    monkeypatch.setattr(
        video,
        "_open_video_writer",
        lambda *args, **kwargs: FakeWriter(),
    )
    source = tmp_path / "input.avi"
    source.write_bytes(b"source")
    output = tmp_path / "output.avi"

    crop_video_file(
        source,
        output,
        margin=0,
        source_format=True,
        stretch_percent=100,
        white_balance=(0.0, 1.0, 1.0),
    )

    pixel = written[0][1, 1].tolist()
    assert pixel[0] in (127, 128)
    assert pixel[1:] == [255, 0]
