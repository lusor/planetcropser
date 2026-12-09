import numpy as np
import pytest

from planetcropser.adjust import (
    MAX_WHITE_BALANCE_GAIN,
    RawAdjustment,
    apply_raw_adjustment,
    compute_raw_adjustment,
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


def test_apply_raw_adjustment_bayer_uses_raw_channel_gains():
    raw = np.array([[20, 40], [40, 80]], dtype=np.uint8)

    rendered = apply_raw_adjustment(
        raw,
        8,
        RawAdjustment((2.0, 1.0, 1.0), 1.0),
        255.0,
    )

    assert rendered.tolist() == [[20, 40], [40, 160]]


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
