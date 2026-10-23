import sys

from planetcropser import cli


def test_default_output_name_uses_input_stem(monkeypatch, tmp_path):
    source = tmp_path / "saturn.raw.ser"
    captured = {}

    def fake_crop_ser_file(input_path, output_path, **kwargs):
        captured["input"] = input_path
        captured["output"] = output_path
        captured["strategy"] = kwargs["strategy"]
        captured["margin"] = kwargs["margin"]
        return 100, 100

    monkeypatch.setattr(cli, "crop_ser_file", fake_crop_ser_file)
    monkeypatch.setattr(sys, "argv", ["planetcropser", str(source)])

    assert cli.main() == 0
    assert captured["input"] == str(source)
    assert captured["output"] == str(tmp_path / "saturn.raw_cropped.ser")
    assert captured["strategy"] == "bright"
    assert captured["margin"] == 0.5


def test_explicit_output_name_is_kept(monkeypatch, tmp_path):
    source = tmp_path / "saturn.ser"
    output = tmp_path / "custom.ser"
    captured = {}

    def fake_crop_ser_file(input_path, output_path, **kwargs):
        captured["output"] = output_path
        captured["strategy"] = kwargs["strategy"]
        return 100, 100

    monkeypatch.setattr(cli, "crop_ser_file", fake_crop_ser_file)
    monkeypatch.setattr(
        sys, "argv", ["planetcropser", str(source), str(output), "--strategy", "circle"]
    )

    assert cli.main() == 0
    assert captured["output"] == str(output)
    assert captured["strategy"] == "circle"


def test_video_input_routes_to_video_processor(monkeypatch, tmp_path):
    source = tmp_path / "saturn.mp4"
    captured = {}

    def fake_crop_video_file(input_path, output_path, **kwargs):
        captured["input"] = input_path
        captured["output"] = output_path
        captured["strategy"] = kwargs["strategy"]
        return 100, 100

    monkeypatch.setattr(cli, "crop_video_file", fake_crop_video_file)
    monkeypatch.setattr(sys, "argv", ["planetcropser", str(source)])

    assert cli.main() == 0
    assert captured["input"] == str(source)
    assert captured["output"] == str(tmp_path / "saturn_cropped.ser")
    assert captured["strategy"] == "bright"