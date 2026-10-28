import sys

import pytest

from planetcropser import cli


def test_default_output_name_uses_input_stem(monkeypatch, tmp_path):
    source = tmp_path / "saturn.raw.ser"
    captured = {}

    def fake_crop_ser_file(input_path, output_path, **kwargs):
        captured["input"] = input_path
        captured["output"] = output_path
        captured.update(kwargs)
        return 100, 100

    monkeypatch.setattr(cli, "crop_ser_file", fake_crop_ser_file)
    monkeypatch.setattr(sys, "argv", ["planetcropser", str(source)])

    assert cli.main() == 0
    assert captured["input"] == str(source)
    assert captured["output"] == str(tmp_path / "saturn.raw_cropped.ser")
    assert captured["blackpoint_percent"] == 10
    assert captured["size_change_percent"] == 15
    assert captured["keep_all"] is False
    assert captured["margin"] == 0.5
    assert captured["min_size"] == 4
    assert captured["max_size"] is None
    assert captured["swap_endianness"] is False
    assert captured["square"] is False


def test_swap_endianness_option_is_passed_to_ser_processor(monkeypatch, tmp_path):
    source = tmp_path / "wrong-endianness.ser"
    captured = {}

    def fake_crop_ser_file(input_path, output_path, **kwargs):
        captured.update(kwargs)
        return 100, 100

    monkeypatch.setattr(cli, "crop_ser_file", fake_crop_ser_file)
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(source), "--swap-endianness"],
    )

    assert cli.main() == 0
    assert captured["swap_endianness"] is True


def test_swap_endianness_option_is_rejected_for_video(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(tmp_path / "input.mp4"), "--swap-endianness"],
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2


def test_keep_all_option_is_passed_to_ser_processor(monkeypatch, tmp_path):
    source = tmp_path / "saturn.ser"
    captured = {}

    def fake_crop_ser_file(input_path, output_path, **kwargs):
        captured.update(kwargs)
        return 100, 100

    monkeypatch.setattr(cli, "crop_ser_file", fake_crop_ser_file)
    monkeypatch.setattr(
        sys, "argv", ["planetcropser", str(source), "--keep-all"]
    )

    assert cli.main() == 0
    assert captured["keep_all"] is True


def test_square_option_is_passed_to_ser_processor(monkeypatch, tmp_path):
    source = tmp_path / "saturn.ser"
    captured = {}

    def fake_crop_ser_file(input_path, output_path, **kwargs):
        captured.update(kwargs)
        return 100, 100

    monkeypatch.setattr(cli, "crop_ser_file", fake_crop_ser_file)
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(source), "--square"],
    )

    assert cli.main() == 0
    assert captured["square"] is True


def test_explicit_output_name_is_kept(monkeypatch, tmp_path):
    source = tmp_path / "saturn.ser"
    output = tmp_path / "custom.ser"
    captured = {}

    def fake_crop_ser_file(input_path, output_path, **kwargs):
        captured["output"] = output_path
        return 100, 100

    monkeypatch.setattr(cli, "crop_ser_file", fake_crop_ser_file)
    monkeypatch.setattr(sys, "argv", ["planetcropser", str(source), str(output)])

    assert cli.main() == 0
    assert captured["output"] == str(output)


def test_blackpoint_percent_can_be_selected_from_cli(monkeypatch, tmp_path):
    source = tmp_path / "saturn.ser"
    captured = {}

    def fake_crop_ser_file(input_path, output_path, **kwargs):
        captured.update(kwargs)
        return 100, 100

    monkeypatch.setattr(cli, "crop_ser_file", fake_crop_ser_file)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "planetcropser",
            str(source),
            "--blackpoint-percent",
            "7.5",
        ],
    )

    assert cli.main() == 0
    assert captured["blackpoint_percent"] == 7.5


def test_size_change_percent_can_be_selected_from_cli(monkeypatch, tmp_path):
    source = tmp_path / "saturn.ser"
    captured = {}

    def fake_crop_ser_file(input_path, output_path, **kwargs):
        captured.update(kwargs)
        return 100, 100

    monkeypatch.setattr(cli, "crop_ser_file", fake_crop_ser_file)
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(source), "--size-change-percent", "7.5"],
    )

    assert cli.main() == 0
    assert captured["size_change_percent"] == 7.5


@pytest.mark.parametrize("value", ["-1", "100", "nan", "inf"])
def test_size_change_percent_must_be_at_least_zero_and_less_than_one_hundred(
    monkeypatch, tmp_path, value
):
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(tmp_path / "input.ser"), "--size-change-percent", value],
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2


def test_size_limits_can_be_selected_from_cli(monkeypatch, tmp_path):
    source = tmp_path / "saturn.ser"
    captured = {}

    def fake_crop_ser_file(input_path, output_path, **kwargs):
        captured.update(kwargs)
        return 100, 100

    monkeypatch.setattr(cli, "crop_ser_file", fake_crop_ser_file)
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(source), "--min-size", "10", "--max-size", "200"],
    )

    assert cli.main() == 0
    assert captured["min_size"] == 10
    assert captured["max_size"] == 200


@pytest.mark.parametrize("value", ["0", "100", "-1", "nan", "inf"])
def test_blackpoint_percent_must_be_between_zero_and_one_hundred(
    monkeypatch, tmp_path, value
):
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(tmp_path / "input.ser"), "--blackpoint-percent", value],
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2


def test_video_input_routes_to_video_processor(monkeypatch, tmp_path):
    source = tmp_path / "saturn.mp4"
    captured = {}

    def fake_crop_video_file(input_path, output_path, **kwargs):
        captured["input"] = input_path
        captured["output"] = output_path
        captured.update(kwargs)
        return 100, 100

    monkeypatch.setattr(cli, "crop_video_file", fake_crop_video_file)
    monkeypatch.setattr(sys, "argv", ["planetcropser", str(source)])

    assert cli.main() == 0
    assert captured["input"] == str(source)
    assert captured["output"] == str(tmp_path / "saturn_cropped.ser")
    assert captured["min_size"] == 4
    assert captured["max_size"] is None
    assert captured["source_format"] is False


def test_source_format_default_output_uses_the_input_extension(monkeypatch, tmp_path):
    source = tmp_path / "saturn.mp4"
    captured = {}

    def fake_crop_video_file(input_path, output_path, **kwargs):
        captured["output"] = output_path
        captured.update(kwargs)
        return 100, 100

    monkeypatch.setattr(cli, "crop_video_file", fake_crop_video_file)
    monkeypatch.setattr(
        sys, "argv", ["planetcropser", str(source), "--source-format"]
    )

    assert cli.main() == 0
    assert captured["output"] == str(tmp_path / "saturn_cropped.mp4")
    assert captured["source_format"] is True


def test_source_format_rejects_a_mismatched_output_extension(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "planetcropser",
            str(tmp_path / "input.mp4"),
            str(tmp_path / "output.ser"),
            "--source-format",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2


@pytest.mark.parametrize("value", ["-1", "-0.5", "nan", "inf"])
def test_margin_must_be_finite_and_non_negative(monkeypatch, tmp_path, value):
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(tmp_path / "input.ser"), "--margin", value],
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2
