import struct

import cv2
import numpy as np
import pytest

from planetcropser import detection
from planetcropser.detection import Detection
from planetcropser.processing import crop_ser_file
from planetcropser.ser import HEADER_SIZE, parse_header


def _write_ser(
    path,
    frames,
    width,
    height,
    timestamps=b"",
    *,
    color_id=0,
    depth=8,
    flag=1,
):
    header = bytearray(HEADER_SIZE)
    header[:14] = b"LUCAM-RECORDER"
    for offset, value in (
        (14, 0),
        (18, color_id),
        (22, flag),
        (26, width),
        (30, height),
        (34, depth),
        (38, len(frames)),
    ):
        struct.pack_into("<I", header, offset, value)
    header[42:53] = b"test-cam-01"
    dtype = np.uint8 if depth == 8 else (">u2" if flag else "<u2")
    data = b"".join(frame.astype(dtype).tobytes() for frame in frames)
    path.write_bytes(bytes(header) + data + timestamps)
    return bytes(header)


def test_crop_preserves_header_metadata_pixels_and_trailing_timestamps(tmp_path, monkeypatch):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    frames = [np.arange(16, dtype=np.uint8).reshape(4, 4)]
    timestamps = struct.pack("<Q", 123456)
    original_header = _write_ser(source, frames, 4, 4, timestamps)

    detections = iter([Detection(2, 2, 2, 2)])
    monkeypatch.setattr(detection, "detect_blackpoint_disk", lambda *args, **kwargs: next(detections))

    dimensions = crop_ser_file(source, output, margin=0)

    result = output.read_bytes()
    output_header = parse_header(result[:HEADER_SIZE])
    assert dimensions == (2, 2)
    assert (output_header.width, output_header.height, output_header.frame_count) == (2, 2, 1)
    assert result[:26] == original_header[:26]
    assert result[34:HEADER_SIZE] == original_header[34:HEADER_SIZE]
    assert np.frombuffer(result[HEADER_SIZE:HEADER_SIZE + 4], dtype=np.uint8).tolist() == [5, 6, 9, 10]
    assert result[-len(timestamps):] == timestamps


def test_crop_rejects_ser_with_extra_trailing_data(tmp_path):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    frames = [np.arange(16, dtype=np.uint8).reshape(4, 4)]
    _write_ser(source, frames, 4, 4, struct.pack("<Q", 123456))
    source.write_bytes(source.read_bytes() + b"extra")

    with pytest.raises(ValueError, match="unexpected trailing data"):
        crop_ser_file(source, output)

    assert not output.exists()


def test_crop_preserves_source_permissions(tmp_path, monkeypatch):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    frames = [np.arange(16, dtype=np.uint8).reshape(4, 4)]
    _write_ser(source, frames, 4, 4)
    source.chmod(0o640)

    detections = iter([Detection(2, 2, 2, 2)])
    monkeypatch.setattr(detection, "detect_blackpoint_disk", lambda *args, **kwargs: next(detections))

    crop_ser_file(source, output, margin=0)

    assert output.stat().st_mode & 0o777 == 0o640


def test_crops_a_bright_object_using_its_box(tmp_path):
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


def test_preserves_rectangular_object_dimensions(tmp_path):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    frame = np.zeros((120, 160), dtype=np.uint8)
    cv2.rectangle(frame, (50, 50), (109, 69), 230, -1)
    _write_ser(source, [frame], 160, 120)

    dimensions = crop_ser_file(source, output, margin=0.5)

    output_header = parse_header(output.read_bytes()[:HEADER_SIZE])
    assert dimensions == (90, 30)
    assert (output_header.width, output_header.height) == (90, 30)


def test_square_crop_uses_the_larger_dimension_for_both_axes(tmp_path):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    frame = np.zeros((120, 160), dtype=np.uint8)
    cv2.rectangle(frame, (50, 50), (109, 69), 230, -1)
    _write_ser(source, [frame], 160, 120)

    dimensions = crop_ser_file(source, output, margin=0.5, square=True)

    output_header = parse_header(output.read_bytes()[:HEADER_SIZE])
    assert dimensions == (90, 90)
    assert (output_header.width, output_header.height) == (90, 90)


def test_auto_crop_pads_margin_at_edges_without_resizing(tmp_path, monkeypatch):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    frame = np.arange(1600, dtype=np.uint8).reshape(40, 40)
    _write_ser(source, [frame], 40, 40)
    detections = iter([Detection(5, 20, 10, 10)])
    monkeypatch.setattr(detection, "detect_blackpoint_disk", lambda *args, **kwargs: next(detections))

    crop_ser_file(source, output)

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

    detections = iter([Detection(2, 2, 2, 2)])
    monkeypatch.setattr(detection, "detect_blackpoint_disk", lambda *args, **kwargs: next(detections))

    crop_ser_file(source, output, margin=0)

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
        "detect_blackpoint_disk",
        lambda *args, **kwargs: Detection(2, 2, 2, 2),
    )

    dimensions = crop_ser_file(source, output, margin=0, swap_endianness=True)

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

    crop_ser_file(source, output, margin=0)

    result = output.read_bytes()
    output_header = parse_header(result[:HEADER_SIZE])
    timestamp_offset = HEADER_SIZE + output_header.frame_size * output_header.frame_count
    output_timestamps = struct.unpack_from("<2Q", result, timestamp_offset)
    assert output_header.frame_count == 2
    assert output_timestamps == (100, 300)
    assert "Dropping SER frame 2" in caplog.text


def test_ser_keep_all_retains_blank_frames_and_timestamps(tmp_path, caplog):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    planet = np.zeros((160, 160), dtype=np.uint8)
    cv2.circle(planet, (80, 80), 30, 230, -1)
    blank = np.zeros_like(planet)
    timestamps = struct.pack("<QQQ", 100, 200, 300)
    _write_ser(source, [planet, blank, planet], 160, 160, timestamps)

    crop_ser_file(source, output, margin=0, keep_all=True)

    result = output.read_bytes()
    output_header = parse_header(result[:HEADER_SIZE])
    timestamp_offset = HEADER_SIZE + output_header.frame_size * output_header.frame_count
    output_timestamps = struct.unpack_from("<3Q", result, timestamp_offset)
    assert output_header.frame_count == 3
    assert output_timestamps == (100, 200, 300)
    assert "Keeping SER frame 2: frame has no nonzero pixels" in caplog.text


def test_ser_keep_all_sizes_crop_from_valid_detections_only(tmp_path):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    planet = np.zeros((160, 160), dtype=np.uint8)
    cv2.circle(planet, (80, 80), 20, 230, -1)
    oversized = np.zeros_like(planet)
    cv2.rectangle(oversized, (30, 30), (129, 129), 230, -1)
    _write_ser(source, [planet, oversized], 160, 160)

    dimensions = crop_ser_file(
        source, output, margin=0, max_size=50, keep_all=True
    )

    output_header = parse_header(output.read_bytes()[:HEADER_SIZE])
    assert dimensions == (41, 41)
    assert output_header.frame_count == 2


def test_ser_drops_detected_planet_clipped_by_frame_edge(tmp_path, caplog, monkeypatch):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    frames = [np.full((160, 160), value, dtype=np.uint8) for value in (1, 2, 3)]
    _write_ser(source, frames, 160, 160)
    detections = iter(
        [
            Detection(80, 80, 60, 60),
            Detection(20, 80, 60, 60),
            Detection(80, 80, 60, 60),
        ]
    )
    monkeypatch.setattr(
        detection, "detect_blackpoint_disk", lambda *args, **kwargs: next(detections)
    )

    crop_ser_file(source, output, margin=0)

    output_header = parse_header(output.read_bytes()[:HEADER_SIZE])
    assert output_header.frame_count == 2
    assert "Dropping SER frame 2: detected box is clipped" in caplog.text


def test_ser_raises_clear_error_when_no_frames_are_detected(tmp_path):
    source = tmp_path / "blank.ser"
    output = tmp_path / "blank-cropped.ser"
    _write_ser(source, [np.zeros((40, 40), dtype=np.uint8)], 40, 40)

    with pytest.raises(ValueError, match="No target detected in any frame"):
        crop_ser_file(source, output)

    assert not output.exists()


@pytest.mark.parametrize("margin", [float("nan"), float("inf"), -0.1])
def test_ser_rejects_invalid_margin(tmp_path, margin):
    with pytest.raises(ValueError, match="Margin"):
        crop_ser_file(
            tmp_path / "missing.ser", tmp_path / "output.ser", margin=margin
        )


def test_crop_ser_attaches_eclipse_diagnostics(tmp_path):
    source = tmp_path / "eclipse.ser"
    output = tmp_path / "output.ser"
    frames = []
    for index in range(2):
        frame = np.zeros((64, 64), dtype=np.uint8)
        cv2.circle(frame, (32, 32), 14, 230, -1)
        cv2.circle(frame, (32, 18 + index), 20, 0, -1)
        frames.append(frame)
    _write_ser(source, frames, 64, 64)

    result = crop_ser_file(
        source, output, eclipse=True, margin=0.0, return_stats=True
    )

    assert result.eclipse_frames is not None
    assert result.eclipse_frames[0].status == "accepted"
    assert result.eclipse_frames[0].contrast is not None
    assert result.eclipse_frames[0].residual is not None


def test_crop_ser_has_no_eclipse_diagnostics_without_eclipse(tmp_path):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    frame = np.zeros((64, 64), dtype=np.uint8)
    cv2.circle(frame, (32, 32), 14, 230, -1)
    _write_ser(source, [frame], 64, 64)

    result = crop_ser_file(source, output, margin=0.0, return_stats=True)

    assert result.eclipse_frames is None


def _read_ser_frames(path):
    data = path.read_bytes()
    header = parse_header(data[:HEADER_SIZE])
    if header.bytes_per_sample == 1:
        dtype = np.dtype("u1")
    else:
        dtype = np.dtype(">u2" if header.little_endian else "<u2")
    shape = (header.height, header.width)
    if header.channels == 3:
        shape += (3,)
    frames = np.frombuffer(
        data[HEADER_SIZE:HEADER_SIZE + header.frame_size * header.frame_count],
        dtype=dtype,
    ).reshape((header.frame_count,) + shape)
    return header, frames


def test_ser_stretch_uses_one_global_scale_across_written_frames(
    tmp_path, monkeypatch
):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    first = np.zeros((4, 4), dtype=np.uint8)
    second = np.zeros((4, 4), dtype=np.uint8)
    first[2, 2] = 100
    second[2, 2] = 200
    _write_ser(source, [first, second], 4, 4)
    monkeypatch.setattr(
        detection,
        "detect_blackpoint_disk",
        lambda *args, **kwargs: Detection(2, 2, 2, 2),
    )

    crop_ser_file(source, output, margin=0, stretch_percent=100)

    _, frames = _read_ser_frames(output)
    assert frames[0].max() in (127, 128)
    assert frames[1].max() == 255


def test_ser_white_balance_triggers_implicit_stretch(tmp_path, monkeypatch):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    frame[2, 2] = (100, 200, 50)
    _write_ser(source, [frame], 4, 4, color_id=100)
    monkeypatch.setattr(
        detection,
        "detect_blackpoint_disk",
        lambda *args, **kwargs: Detection(2, 2, 2, 2),
    )

    crop_ser_file(source, output, margin=0, white_balance="gray-world")

    _, frames = _read_ser_frames(output)
    assert frames[0, 1, 1].tolist() == [255, 255, 255]


def test_ser_explicit_none_white_balance_does_not_stretch(
    tmp_path, monkeypatch
):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    frame[2, 2] = (100, 200, 50)
    _write_ser(source, [frame], 4, 4, color_id=100)
    monkeypatch.setattr(
        detection,
        "detect_blackpoint_disk",
        lambda *args, **kwargs: Detection(2, 2, 2, 2),
    )

    crop_ser_file(source, output, margin=0, white_balance="none")

    _, frames = _read_ser_frames(output)
    assert frames[0, 1, 1].tolist() == [100, 200, 50]


def test_ser_allows_zero_white_balance_gain(tmp_path, monkeypatch):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    frame[2, 2] = (100, 200, 50)
    _write_ser(source, [frame], 4, 4, color_id=100)
    monkeypatch.setattr(
        detection,
        "detect_blackpoint_disk",
        lambda *args, **kwargs: Detection(2, 2, 2, 2),
    )

    crop_ser_file(
        source,
        output,
        margin=0,
        stretch_percent=100,
        white_balance=(0.0, 1.0, 1.0),
    )

    _, frames = _read_ser_frames(output)
    assert frames[0, 1, 1].tolist() == [0, 255, 64]


def test_ser_rejects_all_zero_white_balance_gains(tmp_path):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    _write_ser(source, [np.zeros((4, 4), dtype=np.uint8)], 4, 4)

    with pytest.raises(ValueError, match="At least one"):
        crop_ser_file(source, output, white_balance=(0.0, 0.0, 0.0))

    assert not output.exists()


def test_ser_rejects_explicit_gains_for_mono(tmp_path, monkeypatch):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    _write_ser(source, [np.zeros((4, 4), dtype=np.uint8)], 4, 4)
    monkeypatch.setattr(
        detection,
        "detect_blackpoint_disk",
        lambda *args, **kwargs: Detection(2, 2, 2, 2),
    )

    with pytest.raises(ValueError, match="not supported for mono input"):
        crop_ser_file(source, output, white_balance=(1.0, 1.0, 1.0))

    assert not output.exists()


def test_ser_stretch_preserves_16_bit_depth_and_full_range(
    tmp_path, monkeypatch
):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    frame = np.zeros((4, 4), dtype=np.uint16)
    frame[2, 2] = 1000
    _write_ser(source, [frame], 4, 4, depth=16, flag=0)
    monkeypatch.setattr(
        detection,
        "detect_blackpoint_disk",
        lambda *args, **kwargs: Detection(2, 2, 2, 2),
    )

    crop_ser_file(source, output, margin=0, stretch_percent=50)

    header, frames = _read_ser_frames(output)
    assert header.pixel_depth == 16
    assert frames.dtype == np.dtype("<u2")
    assert int(frames[0, 1, 1]) == 32768


@pytest.mark.parametrize(
    ("color_id", "expected"),
    [
        (8, [[128, 128], [128, 255]]),
        (11, [[32, 64], [64, 255]]),
    ],
)
def test_ser_bayer_white_balance_applies_raw_gains(
    tmp_path, monkeypatch, color_id, expected
):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    frame = np.zeros((4, 4), dtype=np.uint8)
    frame[0, 0] = 20
    frame[0, 1] = 40
    frame[1, 0] = 40
    frame[1, 1] = 80
    _write_ser(source, [frame], 4, 4, color_id=color_id)
    monkeypatch.setattr(
        detection,
        "detect_blackpoint_disk",
        lambda *args, **kwargs: Detection(1, 1, 2, 2),
    )

    crop_ser_file(
        source,
        output,
        margin=0,
        stretch_percent=100,
        white_balance=(2.0, 1.0, 1.0),
    )

    header, frames = _read_ser_frames(output)
    assert header.color_id == color_id
    assert frames[0].tolist() == expected


def test_ser_stretch_stats_ignore_pixels_outside_the_crop(
    tmp_path, monkeypatch
):
    source = tmp_path / "input.ser"
    output = tmp_path / "output.ser"
    frame = np.zeros((8, 8), dtype=np.uint8)
    frame[0, 0] = 255
    frame[6, 6] = 100
    _write_ser(source, [frame], 8, 8)
    monkeypatch.setattr(
        detection,
        "detect_blackpoint_disk",
        lambda *args, **kwargs: Detection(6, 6, 2, 2),
    )

    crop_ser_file(source, output, margin=0, stretch_percent=100)

    _, frames = _read_ser_frames(output)
    assert frames[0].max() == 255
