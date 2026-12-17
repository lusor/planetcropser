import logging
import struct

import cv2
import numpy as np
import pytest
from PIL import Image

from planetcropser import gif as gif_module
from planetcropser.detection import Detection
from planetcropser.gif import (
    GifResult,
    _gains_and_scale,
    _select_frame_indices,
    _white_balance_mode,
    create_gif,
)
from planetcropser.ser import HEADER_SIZE


def _write_ser(path, frames, width, height, color_id=0):
    header = bytearray(HEADER_SIZE)
    header[:14] = b"LUCAM-RECORDER"
    for offset, value in (
        (14, 0),
        (18, color_id),
        (22, 1),
        (26, width),
        (30, height),
        (34, 8),
        (38, len(frames)),
    ):
        struct.pack_into("<I", header, offset, value)
    path.write_bytes(bytes(header) + b"".join(frame.tobytes() for frame in frames))


def _planet_frame(size, background, brightness=230, mark=None):
    frame = np.full((size, size), background, dtype=np.uint8)
    cv2.circle(frame, (size // 2, size // 2), 4, brightness, -1)
    if mark is not None:
        offsets = ((2, 2), (2, -2), (-2, 2), (-2, -2))
        row, column = offsets[mark % len(offsets)]
        frame[size // 2 + row, size // 2 + column] = 22
    return frame


def _write_video(path, frames):
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10,
        (frames[0].shape[1], frames[0].shape[0]),
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MJPEG AVI writer is unavailable")
    for frame in frames:
        writer.write(frame)
    writer.release()


def _bayer_frame(red, green, blue):
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    rgb[..., 0] = red
    rgb[..., 1] = green
    rgb[..., 2] = blue
    raw = np.empty((4, 4), dtype=np.uint8)
    raw[0::2, 0::2] = rgb[0::2, 0::2, 0]
    raw[0::2, 1::2] = rgb[0::2, 1::2, 1]
    raw[1::2, 0::2] = rgb[1::2, 0::2, 1]
    raw[1::2, 1::2] = rgb[1::2, 1::2, 2]
    return raw


def test_select_frame_indices_spreads_evenly_and_includes_ends():
    assert _select_frame_indices(list(range(10)), 5) == [0, 2, 4, 7, 9]
    assert _select_frame_indices([3, 7], 10) == [3, 7]
    assert _select_frame_indices([3, 7], 1) == [3]


def test_create_gif_from_ser_selects_evenly_from_retained_frames(tmp_path):
    source = tmp_path / "saturn.ser"
    output = tmp_path / "saturn.gif"
    frames = [_planet_frame(24, index, mark=index) for index in range(20)]
    _write_ser(source, frames, 24, 24)

    result = create_gif(
        source,
        output,
        duration=1.0,
        fps=10.0,
        margin=0,
    )

    assert isinstance(result, GifResult)
    assert result.source_frame_count == 20
    assert result.output_frame_count == 10
    with Image.open(output) as image:
        assert image.n_frames == 10
        assert image.info["duration"] == 100
        image.seek(0)
        assert max(max(pair) for pair in image.convert("RGB").getextrema()) == 255


def test_create_gif_uses_all_retained_frames_for_short_input(tmp_path):
    source = tmp_path / "short.ser"
    output = tmp_path / "short.gif"
    _write_ser(
        source,
        [_planet_frame(20, index, mark=index) for index in range(5)],
        20,
        20,
    )

    result = create_gif(source, output, duration=10.0, fps=10.0, margin=0)

    assert result.output_frame_count == 5
    with Image.open(output) as image:
        assert image.n_frames == 5


def test_create_gif_omits_dropped_frames(tmp_path):
    source = tmp_path / "dropped.ser"
    output = tmp_path / "dropped.gif"
    planet = _planet_frame(20, 0, mark=0)
    planet2 = _planet_frame(20, 0, mark=1)
    blank = np.zeros_like(planet)
    _write_ser(source, [planet, blank, planet2, blank], 20, 20)

    result = create_gif(source, output, duration=10.0, fps=10.0, margin=0)

    assert result.source_frame_count == 4
    assert result.output_frame_count == 2
    with Image.open(output) as image:
        assert image.n_frames == 2


def test_create_gif_keep_all_includes_fallback_frames(tmp_path):
    source = tmp_path / "kept.ser"
    output = tmp_path / "kept.gif"
    planet = _planet_frame(20, 0, mark=0)
    planet2 = _planet_frame(20, 0, mark=1)
    blank = np.zeros_like(planet)
    _write_ser(source, [planet, blank, planet2, blank], 20, 20)

    result = create_gif(
        source,
        output,
        duration=10.0,
        fps=10.0,
        margin=0,
        keep_all=True,
    )

    assert result.output_frame_count == 4
    with Image.open(output) as image:
        assert image.n_frames == 4


def test_create_gif_debayers_and_uses_gray_world_white_balance(
    tmp_path, monkeypatch
):
    source = tmp_path / "bayer.ser"
    output = tmp_path / "bayer.gif"
    _write_ser(source, [_bayer_frame(200, 100, 50)], 4, 4, color_id=8)
    monkeypatch.setattr(
        gif_module,
        "_detect_frames",
        lambda *args, **kwargs: [Detection(2, 2, 4, 4)],
    )

    result = create_gif(source, output, margin=0, stretch_percent=80)

    assert result.width == 4
    assert result.height == 4
    with Image.open(output) as image:
        image.seek(0)
        pixels = np.asarray(image.convert("RGB"))[1:-1, 1:-1]
        assert np.allclose(pixels.reshape(-1, 3), 203, atol=2)


def test_create_gif_uses_explicit_white_balance(tmp_path, monkeypatch):
    source = tmp_path / "bayer.ser"
    output = tmp_path / "bayer.gif"
    _write_ser(source, [_bayer_frame(200, 100, 50)], 4, 4, color_id=8)
    monkeypatch.setattr(
        gif_module,
        "_detect_frames",
        lambda *args, **kwargs: [Detection(2, 2, 4, 4)],
    )

    create_gif(
        source,
        output,
        margin=0,
        stretch_percent=80,
        white_balance=(1.0, 1.0, 1.0),
    )

    with Image.open(output) as image:
        image.seek(0)
        pixels = np.asarray(image.convert("RGB"))[1:-1, 1:-1]
        assert np.allclose(pixels.reshape(-1, 3), (204, 102, 51), atol=2)


def test_create_gif_rejects_explicit_white_balance_for_mono(tmp_path):
    source = tmp_path / "mono.ser"
    output = tmp_path / "mono.gif"
    _write_ser(source, [_planet_frame(20, 0)], 20, 20)

    with pytest.raises(ValueError, match="not supported for mono input"):
        create_gif(source, output, white_balance=(1.0, 1.0, 1.0))


@pytest.mark.parametrize("white_balance", ["none", "gray-world", "white-patch"])
def test_create_gif_accepts_white_balance_modes_for_mono(
    tmp_path, white_balance
):
    source = tmp_path / "mono.ser"
    output = tmp_path / "mono.gif"
    _write_ser(source, [_planet_frame(20, 0)], 20, 20)

    result = create_gif(
        source,
        output,
        duration=10.0,
        fps=10.0,
        margin=0,
        white_balance=white_balance,
    )

    assert result.output_frame_count == 1


@pytest.mark.parametrize(
    ("color_id", "requested", "expected"),
    [
        (0, None, "none"),
        (0, "none", "none"),
        (0, "gray-world", "none"),
        (0, "white-patch", "none"),
        (100, None, "none"),
        (100, "none", "none"),
        (100, "gray-world", "gray-world"),
        (100, "white-patch", "white-patch"),
        (8, None, "gray-world"),
        (8, "none", "none"),
        (8, "gray-world", "gray-world"),
        (8, "white-patch", "white-patch"),
    ],
)
def test_white_balance_mode_matrix(color_id, requested, expected):
    assert _white_balance_mode(color_id, requested) == expected


def test_white_balance_mode_allows_gains_for_color_but_not_mono():
    gains = (1.0, 0.8, 1.2)

    assert _white_balance_mode(100, gains) == gains
    assert _white_balance_mode(8, gains) == gains
    with pytest.raises(ValueError, match="not supported for mono input"):
        _white_balance_mode(0, gains)


def test_white_patch_uses_channel_maxima():
    image = np.array(
        [
            [[10, 5, 5], [10, 5, 5]],
            [[255, 5, 5], [10, 5, 255]],
        ],
        dtype=np.uint8,
    )

    def frames():
        yield 0, image

    gray_world, _ = _gains_and_scale(
        frames, 100, False, "gray-world", 80
    )
    white_patch, _ = _gains_and_scale(
        frames, 100, False, "white-patch", 80
    )

    pixels = image.reshape(-1, 3)
    means = pixels.mean(axis=0)
    maxima = pixels.max(axis=0)
    assert np.allclose(
        gray_world,
        tuple(float(means.mean()) / float(value) for value in means),
    )
    assert np.allclose(
        white_patch,
        tuple(float(maxima.mean()) / float(value) for value in maxima),
    )


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("gray-world", "1, 14.25, 1.06"),
        ("white-patch", "1, 51, 1"),
    ],
)
def test_gains_and_scale_logs_computed_white_balance(caplog, mode, expected):
    image = np.array(
        [
            [[10, 5, 5], [10, 5, 5]],
            [[255, 5, 5], [10, 5, 255]],
        ],
        dtype=np.uint8,
    )

    def frames():
        yield 0, image

    with caplog.at_level(logging.INFO, logger="planetcropser.adjust"):
        gains, _ = _gains_and_scale(frames, 100, False, mode, 80)

    assert [
        record.message
        for record in caplog.records
        if record.name == "planetcropser.adjust"
    ] == [
        f"White balance {mode} gains (R,G,B): {expected} "
        f"(reuse: --white-balance {expected.replace(', ', ',')})"
    ]


def test_create_gif_from_video(tmp_path):
    source = tmp_path / "saturn.avi"
    output = tmp_path / "saturn.gif"
    frames = []
    for index in range(20):
        frame = np.full((64, 64, 3), index, dtype=np.uint8)
        cv2.circle(frame, (32 + index % 3, 32), 8, (230, 230, 230), -1)
        frames.append(frame)
    _write_video(source, frames)

    result = create_gif(source, output, duration=1.0, fps=10.0, margin=0)

    assert result.source_frame_count == 20
    assert result.output_frame_count == 10
    with Image.open(output) as image:
        assert image.n_frames == 10
        assert image.info["duration"] == 100


def test_create_gif_with_eclipse_uses_a_square_crop(tmp_path):
    source = tmp_path / "eclipse.ser"
    output = tmp_path / "eclipse.gif"
    frames = []
    for index in range(2):
        frame = np.zeros((64, 64), dtype=np.uint8)
        cv2.circle(frame, (32, 32), 14, 230, -1)
        cv2.circle(frame, (32, 18 + index), 20, 0, -1)
        frames.append(frame)
    _write_ser(source, frames, 64, 64)

    result = create_gif(
        source,
        output,
        duration=1.0,
        fps=10.0,
        size_change_percent=30.0,
        eclipse=True,
        margin=0,
    )

    assert result.width == result.height
    assert result.width >= 28
    assert result.eclipse_frames is not None
    assert result.eclipse_frames[0].status == "accepted"
    assert result.eclipse_frames[0].contrast is not None
    with Image.open(output) as image:
        assert image.n_frames == 2
