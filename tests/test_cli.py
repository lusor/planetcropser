import logging
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from planetcropser import __version__, cli
from planetcropser.eclipse_stats import EclipseFrameDiagnostic
from planetcropser.gif import GifResult
from planetcropser.processing import CropResult


def test_version_flag_prints_package_version(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["planetcropser", "--version"])

    with pytest.raises(SystemExit) as excinfo:
        cli.main()

    assert excinfo.value.code == 0
    assert capsys.readouterr().out.strip() == f"planetcropser {__version__}"


def test_no_winjupos_output_name_uses_input_stem(monkeypatch, tmp_path):
    source = tmp_path / "saturn.raw.ser"
    source.write_bytes(b"")
    captured = {}

    def fake_crop_ser_file(input_path, output_path, **kwargs):
        captured["input"] = input_path
        captured["output"] = output_path
        captured.update(kwargs)
        return 100, 100

    monkeypatch.setattr(cli, "crop_ser_file", fake_crop_ser_file)
    monkeypatch.setattr(
        sys, "argv", ["planetcropser", str(source), "--no-winjupos"]
    )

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


def test_winjupos_naming_is_on_by_default(monkeypatch, tmp_path):
    source = tmp_path / "saturn.ser"
    fixture = Path(__file__).parent / "fixtures" / "saturn1_frame1.ser"
    source.write_bytes(fixture.read_bytes())
    captured = {}

    def fake_crop_ser_file(input_path, output_path, **kwargs):
        captured["output"] = output_path
        return 100, 100

    monkeypatch.setattr(cli, "crop_ser_file", fake_crop_ser_file)
    monkeypatch.setattr(sys, "argv", ["planetcropser", str(source)])

    assert cli.main() == 0
    assert captured["output"] == str(
        tmp_path / "2026-09-22-2253_9_saturn_cropped.ser"
    )


def test_eclipse_disables_winjupos_naming_by_default(monkeypatch, tmp_path):
    source = tmp_path / "saturn.ser"
    fixture = Path(__file__).parent / "fixtures" / "saturn1_frame1.ser"
    source.write_bytes(fixture.read_bytes())
    captured = {}

    def fake_crop_ser_file(input_path, output_path, **kwargs):
        captured["output"] = output_path
        return 100, 100

    monkeypatch.setattr(cli, "crop_ser_file", fake_crop_ser_file)
    monkeypatch.setattr(
        sys, "argv", ["planetcropser", str(source), "--eclipse"]
    )

    assert cli.main() == 0
    assert captured["output"] == str(tmp_path / "saturn_cropped.ser")


def test_eclipse_respects_explicit_winjupos(monkeypatch, tmp_path):
    source = tmp_path / "saturn.ser"
    fixture = Path(__file__).parent / "fixtures" / "saturn1_frame1.ser"
    source.write_bytes(fixture.read_bytes())
    captured = {}

    def fake_crop_ser_file(input_path, output_path, **kwargs):
        captured["output"] = output_path
        return 100, 100

    monkeypatch.setattr(cli, "crop_ser_file", fake_crop_ser_file)
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(source), "--eclipse", "--winjupos"],
    )

    assert cli.main() == 0
    assert captured["output"] == str(
        tmp_path / "2026-09-22-2253_9_saturn_cropped.ser"
    )


def test_winjupos_option_uses_mid_capture_time_for_ser(monkeypatch, tmp_path):
    source = tmp_path / "saturn.ser"
    start = datetime(2026, 9, 22, 22, 53, 52, tzinfo=timezone.utc)
    epoch = datetime(1, 1, 1, tzinfo=timezone.utc)
    delta = start - epoch
    ticks = (delta.days * 86400 + delta.seconds) * 10_000_000
    header = bytearray(178)
    header[:14] = b"LUCAM-RECORDER"
    for offset, value in (
        (18, 0),
        (22, 1),
        (26, 1),
        (30, 1),
        (34, 8),
        (38, 3),
    ):
        struct.pack_into("<I", header, offset, value)
    struct.pack_into("<Q", header, 170, ticks)
    timestamps = b"".join(
        struct.pack("<Q", ticks + index * 20_000_000) for index in range(3)
    )
    source.write_bytes(bytes(header) + b"\x00\x00\x00" + timestamps)
    captured = {}

    def fake_crop_ser_file(input_path, output_path, **kwargs):
        captured["output"] = output_path
        return 100, 100

    monkeypatch.setattr(cli, "crop_ser_file", fake_crop_ser_file)
    monkeypatch.setattr(
        sys, "argv", ["planetcropser", str(source), "--winjupos"]
    )

    assert cli.main() == 0
    assert captured["output"] == str(
        tmp_path / "2026-09-22-2253_9_saturn_cropped.ser"
    )


def test_winjupos_option_prefers_a_timestamp_in_the_source_name(monkeypatch, tmp_path):
    source = tmp_path / "2026-09-11-1506_4-saturn.avi"
    source.write_bytes(b"")
    captured = {}

    def fake_crop_video_file(input_path, output_path, **kwargs):
        captured["output"] = output_path
        return 100, 100

    monkeypatch.setattr(cli, "crop_video_file", fake_crop_video_file)
    monkeypatch.setattr(
        sys, "argv", ["planetcropser", str(source), "--winjupos"]
    )

    assert cli.main() == 0
    assert captured["output"] == str(
        tmp_path / "2026-09-11-1506_4_saturn_cropped.ser"
    )


def test_swap_endianness_option_is_passed_to_ser_processor(monkeypatch, tmp_path):
    source = tmp_path / "wrong-endianness.ser"
    source.write_bytes(b"")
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
    source.write_bytes(b"")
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
    source.write_bytes(b"")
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


def test_eclipse_option_is_passed_to_ser_processor(monkeypatch, tmp_path):
    source = tmp_path / "saturn.ser"
    source.write_bytes(b"")
    captured = {}

    def fake_crop_ser_file(input_path, output_path, **kwargs):
        captured.update(kwargs)
        return 100, 100

    monkeypatch.setattr(cli, "crop_ser_file", fake_crop_ser_file)
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(source), "--eclipse"],
    )

    assert cli.main() == 0
    assert captured["eclipse"] is True


def _eclipse_diagnostics():
    return (
        EclipseFrameDiagnostic(0, "accepted", 20.0, 180.0, 0.2, 0.5, 90, 100),
        EclipseFrameDiagnostic(1, "accepted", 21.0, 181.0, 0.3, 0.7, 91, 100),
    )


def test_eclipse_stats_are_logged_after_processing(monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO)
    source = tmp_path / "saturn.ser"
    source.write_bytes(b"source")

    def fake_crop_ser_file(input_path, output_path, **kwargs):
        return CropResult(100, 100, 2, 2, _eclipse_diagnostics())

    monkeypatch.setattr(cli, "crop_ser_file", fake_crop_ser_file)
    monkeypatch.setattr(
        sys, "argv", ["planetcropser", str(source), "--eclipse"]
    )

    assert cli.main() == 0
    assert "Eclipse circle quality:" in caplog.text
    assert "radius step" in caplog.text
    assert caplog.text.index("Wrote") < caplog.text.index("Eclipse circle quality:")


def test_no_eclipse_stats_suppresses_the_report(monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO)
    source = tmp_path / "saturn.ser"
    source.write_bytes(b"source")

    def fake_crop_ser_file(input_path, output_path, **kwargs):
        return CropResult(100, 100, 2, 2, _eclipse_diagnostics())

    monkeypatch.setattr(cli, "crop_ser_file", fake_crop_ser_file)
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(source), "--eclipse", "--no-eclipse-stats"],
    )

    assert cli.main() == 0
    assert "Eclipse circle quality:" not in caplog.text


def test_no_eclipse_stats_requires_eclipse(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(tmp_path / "saturn.ser"), "--no-eclipse-stats"],
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2


def test_gif_eclipse_stats_are_logged_after_processing(
    monkeypatch, tmp_path, caplog
):
    caplog.set_level(logging.INFO)
    source = tmp_path / "saturn.ser"
    source.write_bytes(b"")

    def fake_create_gif(input_path, output_path, **kwargs):
        return GifResult(120, 80, 2, 2, _eclipse_diagnostics())

    monkeypatch.setattr(cli, "create_gif", fake_create_gif)
    monkeypatch.setattr(
        sys, "argv", ["planetcropser", str(source), "--gif", "--eclipse"]
    )

    assert cli.main() == 0
    assert "Eclipse circle quality:" in caplog.text
    assert caplog.text.index("Wrote") < caplog.text.index("Eclipse circle quality:")


def test_eclipse_option_conflicts_with_square(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(tmp_path / "saturn.ser"), "--eclipse", "--square"],
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2


def test_explicit_output_name_is_kept(monkeypatch, tmp_path):
    source = tmp_path / "saturn.ser"
    source.write_bytes(b"")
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
    source.write_bytes(b"")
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
    source.write_bytes(b"")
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
    source.write_bytes(b"")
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


def test_delete_keeps_the_source_when_too_many_frames_were_dropped(
    monkeypatch, tmp_path, caplog
):
    caplog.set_level(logging.INFO)
    source = tmp_path / "saturn.ser"
    source.write_bytes(b"source")

    def fake_crop_ser_file(input_path, output_path, **kwargs):
        return CropResult(100, 100, 3, 1)

    monkeypatch.setattr(cli, "crop_ser_file", fake_crop_ser_file)
    monkeypatch.setattr(
        sys, "argv", ["planetcropser", str(source), "--delete"]
    )

    assert cli.main() == 0
    assert source.exists()
    assert "exceeding the 1% limit" in caplog.text


def test_delete_removes_the_source_within_the_drop_limit(
    monkeypatch, tmp_path, caplog
):
    caplog.set_level(logging.INFO)
    source = tmp_path / "saturn.ser"
    source.write_bytes(b"source")

    def fake_crop_ser_file(input_path, output_path, **kwargs):
        return CropResult(100, 100, 10, 10)

    monkeypatch.setattr(cli, "crop_ser_file", fake_crop_ser_file)
    monkeypatch.setattr(
        sys, "argv", ["planetcropser", str(source), "--delete"]
    )

    assert cli.main() == 0
    assert not source.exists()
    assert f"Deleted {source}" in caplog.text
    assert caplog.text.index("Wrote") < caplog.text.index(f"Deleted {source}")


def test_watch_option_routes_to_watch_directory(monkeypatch, tmp_path):
    captured = {}

    def fake_watch_directory(directory, **kwargs):
        captured["directory"] = directory
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(cli.watch, "watch_directory", fake_watch_directory)
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(tmp_path), "--watch", "--delete"],
    )

    assert cli.main() == 0
    assert captured["directory"] == tmp_path
    assert captured["delete"] is True
    assert captured["max_dropped_percent"] == 1
    assert captured["swap_endianness"] is False
    assert captured["winjupos"] is True


def test_winjupos_option_is_forwarded_to_watch_directory(monkeypatch, tmp_path):
    captured = {}

    def fake_watch_directory(directory, **kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(cli.watch, "watch_directory", fake_watch_directory)
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(tmp_path), "--watch", "--winjupos"],
    )

    assert cli.main() == 0
    assert captured["winjupos"] is True


def test_eclipse_disables_winjupos_for_watch_directory(monkeypatch, tmp_path):
    captured = {}

    def fake_watch_directory(directory, **kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(cli.watch, "watch_directory", fake_watch_directory)
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(tmp_path), "--watch", "--eclipse"],
    )

    assert cli.main() == 0
    assert captured["winjupos"] is False


def test_no_eclipse_stats_is_passed_to_watch_directory(monkeypatch, tmp_path):
    captured = {}

    def fake_watch_directory(directory, **kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(cli.watch, "watch_directory", fake_watch_directory)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "planetcropser",
            str(tmp_path),
            "--watch",
            "--eclipse",
            "--no-eclipse-stats",
        ],
    )

    assert cli.main() == 0
    assert captured["eclipse_stats"] is False


def test_eclipse_respects_explicit_winjupos_for_watch_directory(
    monkeypatch, tmp_path
):
    captured = {}

    def fake_watch_directory(directory, **kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(cli.watch, "watch_directory", fake_watch_directory)
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(tmp_path), "--watch", "--eclipse", "--winjupos"],
    )

    assert cli.main() == 0
    assert captured["winjupos"] is True


def test_watch_rejects_an_explicit_output_path(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(tmp_path), str(tmp_path / "output.ser"), "--watch"],
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2


def test_watch_rejects_a_non_directory_input(monkeypatch, tmp_path):
    source = tmp_path / "input.ser"
    source.write_bytes(b"")

    monkeypatch.setattr(
        sys, "argv", ["planetcropser", str(source), "--watch"]
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2


def test_video_input_routes_to_video_processor(monkeypatch, tmp_path):
    source = tmp_path / "saturn.mp4"
    source.write_bytes(b"")
    captured = {}

    def fake_crop_video_file(input_path, output_path, **kwargs):
        captured["input"] = input_path
        captured["output"] = output_path
        captured.update(kwargs)
        return 100, 100

    monkeypatch.setattr(cli, "crop_video_file", fake_crop_video_file)
    monkeypatch.setattr(
        sys, "argv", ["planetcropser", str(source), "--no-winjupos"]
    )

    assert cli.main() == 0
    assert captured["input"] == str(source)
    assert captured["output"] == str(tmp_path / "saturn_cropped.ser")
    assert captured["min_size"] == 4
    assert captured["max_size"] is None
    assert captured["source_format"] is False


def test_source_format_default_output_uses_the_input_extension(monkeypatch, tmp_path):
    source = tmp_path / "saturn.mp4"
    source.write_bytes(b"")
    captured = {}

    def fake_crop_video_file(input_path, output_path, **kwargs):
        captured["output"] = output_path
        captured.update(kwargs)
        return 100, 100

    monkeypatch.setattr(cli, "crop_video_file", fake_crop_video_file)
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(source), "--source-format", "--no-winjupos"],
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


@pytest.mark.parametrize("suffix", [".ser", ".mp4"])
def test_missing_input_file_reports_a_clear_error(
    monkeypatch, tmp_path, capsys, suffix
):
    source = tmp_path / f"missing{suffix}"
    monkeypatch.setattr(sys, "argv", ["planetcropser", str(source)])

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2
    assert "Input file does not exist" in capsys.readouterr().err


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


def test_gif_defaults_to_input_stem_and_forwards_options(monkeypatch, tmp_path):
    source = tmp_path / "saturn.ser"
    source.write_bytes(b"")
    captured = {}

    def fake_create_gif(input_path, output_path, **kwargs):
        captured["input"] = input_path
        captured["output"] = output_path
        captured.update(kwargs)
        return GifResult(120, 80, 20, 10)

    monkeypatch.setattr(cli, "create_gif", fake_create_gif)
    monkeypatch.setattr(sys, "argv", ["planetcropser", str(source), "--gif"])

    assert cli.main() == 0
    assert captured["input"] == source
    assert captured["output"] == tmp_path / "saturn.gif"
    assert captured["duration"] == 10.0
    assert captured["fps"] == 10.0
    assert captured["stretch_percent"] == 100.0
    assert captured["white_balance"] is None
    assert captured["margin"] == 0.5
    assert captured["keep_all"] is False
    assert captured["square"] is False


def test_gif_accepts_an_explicit_gif_output(monkeypatch, tmp_path):
    source = tmp_path / "saturn.ser"
    source.write_bytes(b"")
    output = tmp_path / "custom.gif"
    captured = {}

    def fake_create_gif(input_path, output_path, **kwargs):
        captured["output"] = output_path
        return GifResult(120, 80, 20, 10)

    monkeypatch.setattr(cli, "create_gif", fake_create_gif)
    monkeypatch.setattr(
        sys, "argv", ["planetcropser", str(source), str(output), "--gif"]
    )

    assert cli.main() == 0
    assert captured["output"] == output


def test_gif_options_can_be_selected_from_cli(monkeypatch, tmp_path):
    source = tmp_path / "saturn.ser"
    source.write_bytes(b"")
    captured = {}

    def fake_create_gif(input_path, output_path, **kwargs):
        captured.update(kwargs)
        return GifResult(120, 80, 20, 10)

    monkeypatch.setattr(cli, "create_gif", fake_create_gif)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "planetcropser",
            str(source),
            "--gif",
            "--gif-duration",
            "2.5",
            "--gif-fps",
            "12.5",
            "--stretch-percent",
            "90",
            "--white-balance",
            "1.0,0.8,1.2",
        ],
    )

    assert cli.main() == 0
    assert captured["duration"] == 2.5
    assert captured["fps"] == 12.5
    assert captured["stretch_percent"] == 90.0
    assert captured["white_balance"] == (1.0, 0.8, 1.2)


def test_gif_output_must_end_in_gif(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "planetcropser",
            str(tmp_path / "input.ser"),
            str(tmp_path / "output.ser"),
            "--gif",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2


def test_gif_input_is_rejected(monkeypatch, tmp_path, capsys):
    source = tmp_path / "input.gif"
    source.write_bytes(b"")
    monkeypatch.setattr(sys, "argv", ["planetcropser", str(source), "--gif"])

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2
    assert "GIF input is not supported" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra",
    [
        ["--watch"],
        ["--delete"],
        ["--source-format"],
        ["--winjupos"],
        ["--no-winjupos"],
    ],
)
def test_gif_rejects_conflicting_options(monkeypatch, tmp_path, extra):
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(tmp_path / "input.ser"), "--gif", *extra],
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2


def test_gif_options_require_gif(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(tmp_path / "input.ser"), "--gif-duration", "5"],
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2


def test_max_dropped_percent_requires_delete(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(tmp_path / "input.ser"), "--max-dropped-percent", "5"],
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2


def test_gif_input_is_rejected_outside_gif_mode(monkeypatch, tmp_path, capsys):
    source = tmp_path / "input.gif"
    source.write_bytes(b"")
    monkeypatch.setattr(sys, "argv", ["planetcropser", str(source)])

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2
    assert "GIF input is not supported" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["none", "gray-world", "white-patch"])
def test_gif_named_white_balance_is_forwarded(monkeypatch, tmp_path, value):
    source = tmp_path / "saturn.ser"
    source.write_bytes(b"")
    captured = {}

    def fake_create_gif(input_path, output_path, **kwargs):
        captured.update(kwargs)
        return GifResult(120, 80, 20, 10)

    monkeypatch.setattr(cli, "create_gif", fake_create_gif)
    monkeypatch.setattr(
        sys,
        "argv",
        ["planetcropser", str(source), "--gif", "--white-balance", value],
    )

    assert cli.main() == 0
    assert captured["white_balance"] == value


def test_gif_auto_white_balance_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "planetcropser",
            str(tmp_path / "input.ser"),
            "--gif",
            "--white-balance",
            "auto",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2


def test_non_gif_adjustment_options_are_forwarded(monkeypatch, tmp_path):
    source = tmp_path / "saturn.ser"
    source.write_bytes(b"")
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
            "--no-winjupos",
            "--stretch-percent",
            "80",
            "--white-balance",
            "gray-world",
        ],
    )

    assert cli.main() == 0
    assert captured["stretch_percent"] == 80.0
    assert captured["white_balance"] == "gray-world"


def test_non_gif_adjustment_options_default_to_none(monkeypatch, tmp_path):
    source = tmp_path / "saturn.ser"
    source.write_bytes(b"")
    captured = {}

    def fake_crop_ser_file(input_path, output_path, **kwargs):
        captured.update(kwargs)
        return 100, 100

    monkeypatch.setattr(cli, "crop_ser_file", fake_crop_ser_file)
    monkeypatch.setattr(
        sys, "argv", ["planetcropser", str(source), "--no-winjupos"]
    )

    assert cli.main() == 0
    assert captured["stretch_percent"] is None
    assert captured["white_balance"] is None


def test_adjustment_options_are_forwarded_to_watch_directory(
    monkeypatch, tmp_path
):
    captured = {}

    def fake_watch_directory(directory, **kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(cli.watch, "watch_directory", fake_watch_directory)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "planetcropser",
            str(tmp_path),
            "--watch",
            "--stretch-percent",
            "90",
            "--white-balance",
            "white-patch",
        ],
    )

    assert cli.main() == 0
    assert captured["stretch_percent"] == 90.0
    assert captured["white_balance"] == "white-patch"


def test_white_balance_allows_zero_gain_from_cli(monkeypatch, tmp_path):
    source = tmp_path / "saturn.ser"
    source.write_bytes(b"")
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
            "--no-winjupos",
            "--white-balance",
            "0,1,1",
        ],
    )

    assert cli.main() == 0
    assert captured["white_balance"] == (0.0, 1.0, 1.0)


@pytest.mark.parametrize("value", ["65536,1,1", "0,0,0", "-1,1,1"])
def test_white_balance_rejects_invalid_gains_from_cli(
    monkeypatch, tmp_path, value
):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "planetcropser",
            str(tmp_path / "input.ser"),
            "--white-balance",
            value,
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2


def test_old_gif_adjustment_flags_are_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "planetcropser",
            str(tmp_path / "input.ser"),
            "--gif",
            "--gif-stretch-percent",
            "90",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2
