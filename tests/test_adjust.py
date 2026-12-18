import logging

import numpy as np
import pytest

from planetcropser.adjust import (
    MAX_WHITE_BALANCE_GAIN,
    RawAdjustment,
    apply_raw_adjustment,
    compute_raw_adjustment,
    log_computed_white_balance,
    normalize_white_balance,
    resolve_adjustment,
    white_balance_mode,
)


def test_normalize_white_balance_allows_zero_and_caps_gain():
    assert normalize_white_balance("0,1,2") == (0.0, 1.0, 2.0)
    assert normalize_white_balance(f"{MAX_WHITE_BALANCE_GAIN:g},1,1") == (
        MAX_WHITE_BALANCE_GAIN,
        1.0,
        1.0,
    )


@pytest.mark.parametrize(
    "value",
    [
        "65536,1,1",
        "0,0,0",
        "-1,1,1",
        "nan,1,1",
        "inf,1,1",
        "1,2",
        "auto",
    ],
)
def test_normalize_white_balance_rejects_invalid_gains(value):
    with pytest.raises(ValueError):
        normalize_white_balance(value)


@pytest.mark.parametrize(
    ("color_id", "requested", "bayer_default", "expected"),
    [
        (0, None, "gray-world", "none"),
        (0, "gray-world", "gray-world", "none"),
        (0, "white-patch", "gray-world", "none"),
        (0, "none", "gray-world", "none"),
        (100, None, "gray-world", "none"),
        (100, "gray-world", "gray-world", "gray-world"),
        (8, None, "gray-world", "gray-world"),
        (8, None, "none", "none"),
    ],
)
def test_white_balance_mode_defaults(
    color_id, requested, bayer_default, expected
):
    assert (
        white_balance_mode(
            color_id,
            requested,
            bayer_default=bayer_default,
        )
        == expected
    )


def test_white_balance_mode_allows_gains_for_color_but_not_mono():
    gains = (0.0, 0.8, 1.2)

    assert white_balance_mode(100, gains) == gains
    assert white_balance_mode(8, gains) == gains
    with pytest.raises(ValueError, match="not supported for mono input"):
        white_balance_mode(0, gains)


def test_resolve_adjustment_adds_implicit_stretch_for_active_white_balance():
    assert resolve_adjustment(100, None, "gray-world") == ("gray-world", 100.0)
    assert resolve_adjustment(100, None, "none") == ("none", None)
    assert resolve_adjustment(100, None, None) == ("none", None)
    assert resolve_adjustment(100, 50, None) == ("none", 50.0)
    assert resolve_adjustment(0, None, "gray-world") == ("none", None)
    assert resolve_adjustment(8, None, None, bayer_default="gray-world") == (
        "gray-world",
        100.0,
    )


def test_compute_raw_adjustment_uses_one_global_scale():
    first = np.zeros((4, 4), dtype=np.uint8)
    second = np.zeros((4, 4), dtype=np.uint8)
    first[0, 0] = 100
    second[0, 0] = 200

    adjustment = compute_raw_adjustment(
        [first, second],
        0,
        "none",
        100.0,
        255.0,
    )

    assert adjustment.gains == (1.0, 1.0, 1.0)
    assert adjustment.scale == pytest.approx(255.0 / 200.0)
    assert apply_raw_adjustment(first, 0, adjustment, 255.0)[0, 0] in (127, 128)
    assert apply_raw_adjustment(second, 0, adjustment, 255.0)[0, 0] == 255


def test_compute_raw_adjustment_gray_world_uses_global_channel_means():
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    frame[0, 0] = (100, 200, 50)

    adjustment = compute_raw_adjustment(
        [frame],
        100,
        "gray-world",
        100.0,
        255.0,
    )

    assert adjustment.gains == pytest.approx((7 / 6, 7 / 12, 7 / 3))
    rendered = apply_raw_adjustment(frame, 100, adjustment, 255.0)
    assert rendered[0, 0].tolist() == [255, 255, 255]


@pytest.mark.parametrize("mode", ["gray-world", "white-patch"])
def test_compute_raw_adjustment_logs_normalized_computed_gains(caplog, mode):
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    frame[0, 0] = (100, 200, 50)

    with caplog.at_level(logging.INFO, logger="planetcropser.adjust"):
        adjustment = compute_raw_adjustment(
            [frame], 100, mode, 100.0, 255.0
        )

    assert adjustment.gains == pytest.approx((7 / 6, 7 / 12, 7 / 3))
    assert [
        record.message
        for record in caplog.records
        if record.name == "planetcropser.adjust"
    ] == [
        f"White balance {mode} gains (R,G,B): 2, 1, 4 "
        "(reuse: --white-balance 2,1,4)"
    ]


@pytest.mark.parametrize(
    ("color_id", "mode"),
    [
        (100, "none"),
        (100, (1.0, 2.0, 3.0)),
        (0, "gray-world"),
    ],
)
def test_no_gain_log_when_white_balance_is_not_computed(caplog, color_id, mode):
    frame = (
        np.full((2, 2), 100, dtype=np.uint8)
        if color_id == 0
        else np.full((2, 2, 3), (100, 200, 50), dtype=np.uint8)
    )

    with caplog.at_level(logging.INFO, logger="planetcropser.adjust"):
        compute_raw_adjustment([frame], color_id, mode, 100.0, 255.0)

    assert not [
        record
        for record in caplog.records
        if record.name == "planetcropser.adjust"
    ]


def test_no_gain_log_when_computed_gains_are_identity(caplog):
    frame = np.full((2, 2, 3), (50, 50, 50), dtype=np.uint8)

    with caplog.at_level(logging.INFO, logger="planetcropser.adjust"):
        adjustment = compute_raw_adjustment(
            [frame], 100, "gray-world", 100.0, 255.0
        )

    assert adjustment.gains == pytest.approx((1.0, 1.0, 1.0))
    assert not [
        record
        for record in caplog.records
        if record.name == "planetcropser.adjust"
    ]


def test_logged_gains_are_normalized_and_rounded_without_affecting_values(caplog):
    with caplog.at_level(logging.INFO, logger="planetcropser.adjust"):
        log_computed_white_balance("white-patch", (1.234, 0.823, 2.0))
        log_computed_white_balance("white-patch", (1.001, 1.0, 1.004))

    assert [
        record.message
        for record in caplog.records
        if record.name == "planetcropser.adjust"
    ] == [
        "White balance white-patch gains (R,G,B): 1.5, 1, 2.43 "
        "(reuse: --white-balance 1.5,1,2.43)"
    ]


@pytest.mark.parametrize(
    ("color_id", "expected"),
    [
        (8, [[40, 40], [40, 80]]),
        (11, [[20, 40], [40, 160]]),
    ],
)
def test_apply_raw_adjustment_bayer_uses_raw_channel_gains(
    color_id, expected
):
    raw = np.array([[20, 40], [40, 80]], dtype=np.uint8)

    rendered = apply_raw_adjustment(
        raw,
        color_id,
        RawAdjustment((2.0, 1.0, 1.0), 1.0),
        255.0,
    )

    assert rendered.tolist() == expected


def test_apply_raw_adjustment_preserves_16_bit_byte_order():
    raw = np.array([[1000, 2000]], dtype=">u2")

    rendered = apply_raw_adjustment(
        raw,
        0,
        RawAdjustment((1.0, 1.0, 1.0), 2.0),
        65535.0,
    )

    assert rendered.dtype == np.dtype(">u2")
    assert rendered.tolist() == [[2000, 4000]]
