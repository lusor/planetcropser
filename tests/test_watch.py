import logging
import os
import struct
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from planetcropser import watch
from planetcropser.eclipse_stats import EclipseFrameDiagnostic
from planetcropser.pipeline import ProcessOutcome
from planetcropser.processing import CropResult
from planetcropser.ser import HEADER_SIZE


def _write_ser(path, frames, width, height, timestamps=b"", trailing=b""):
    header = bytearray(HEADER_SIZE)
    header[:14] = b"LUCAM-RECORDER"
    for offset, value in (
        (14, 0),
        (18, 0),
        (22, 1),
        (26, width),
        (30, height),
        (34, 8),
        (38, len(frames)),
    ):
        struct.pack_into("<I", header, offset, value)
    path.write_bytes(
        bytes(header)
        + b"".join(frame.tobytes() for frame in frames)
        + timestamps
        + trailing
    )
    return bytes(header)


def _age(path, seconds=30):
    timestamp = time.time() - seconds
    os.utime(path, (timestamp, timestamp))


def _write_video(path, frame):
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10,
        (frame.shape[1], frame.shape[0]),
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MJPEG AVI writer is unavailable")
    writer.write(frame)
    writer.release()


def test_ser_completion_accepts_files_without_timestamps(tmp_path):
    source = tmp_path / "input.ser"
    _write_ser(source, [np.zeros((4, 4), dtype=np.uint8)], 4, 4)
    _age(source)

    assert watch.is_file_complete(source, open_identities=set())


def test_ser_completion_accepts_files_with_timestamps(tmp_path):
    source = tmp_path / "input.ser"
    _write_ser(
        source,
        [np.zeros((4, 4), dtype=np.uint8)],
        4,
        4,
        timestamps=struct.pack("<Q", 123),
    )
    _age(source)

    assert watch.is_file_complete(source, open_identities=set())


def test_ser_completion_rejects_partial_frame_data(tmp_path):
    source = tmp_path / "input.ser"
    _write_ser(source, [np.zeros((4, 4), dtype=np.uint8)], 4, 4)
    source.write_bytes(source.read_bytes()[:-1])
    _age(source)

    complete, reason = watch.check_file_complete(source, open_identities=set())

    assert not complete
    assert "frame data is incomplete" in reason


def test_ser_completion_rejects_partial_timestamp_data(tmp_path):
    source = tmp_path / "input.ser"
    _write_ser(
        source,
        [np.zeros((4, 4), dtype=np.uint8)],
        4,
        4,
        timestamps=struct.pack("<Q", 123)[:4],
    )
    _age(source)

    complete, reason = watch.check_file_complete(source, open_identities=set())

    assert not complete
    assert "timestamp data is incomplete" in reason


def test_ser_completion_rejects_extra_trailing_data(tmp_path):
    source = tmp_path / "input.ser"
    _write_ser(
        source,
        [np.zeros((4, 4), dtype=np.uint8)],
        4,
        4,
        timestamps=struct.pack("<Q", 123),
        trailing=b"x",
    )
    _age(source)

    complete, reason = watch.check_file_complete(source, open_identities=set())

    assert not complete
    assert "unexpected trailing data" in reason


def test_recently_modified_file_is_not_complete(tmp_path):
    source = tmp_path / "input.ser"
    _write_ser(source, [np.zeros((4, 4), dtype=np.uint8)], 4, 4)

    complete, reason = watch.check_file_complete(source, open_identities=set())

    assert not complete
    assert "modified" in reason


def test_file_open_by_another_process_is_not_complete(tmp_path):
    source = tmp_path / "input.ser"
    _write_ser(source, [np.zeros((4, 4), dtype=np.uint8)], 4, 4)
    _age(source)
    status = source.stat()

    complete, reason = watch.check_file_complete(
        source, open_identities={(status.st_dev, status.st_ino)}
    )

    assert not complete
    assert "still open" in reason


def test_process_pending_processes_ser_and_deletes_the_source(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    source = tmp_path / "saturn.ser"
    frame = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(frame, (50, 50), 20, 230, -1)
    _write_ser(source, [frame], 100, 100)
    _age(source)

    processed = watch.process_pending_files(
        tmp_path, delete=True, winjupos=False
    )

    assert processed == 1
    assert not source.exists()
    assert (tmp_path / "saturn_cropped.ser").exists()
    assert "Processing" in caplog.text
    assert "Wrote" in caplog.text
    assert caplog.text.index("Wrote") < caplog.text.index("Deleted")


def test_process_pending_uses_winjupos_naming_by_default(tmp_path, monkeypatch):
    source = tmp_path / "saturn.ser"
    fixture = Path(__file__).parent / "fixtures" / "saturn1_frame1.ser"
    source.write_bytes(fixture.read_bytes())
    _age(source)
    captured = {}

    def fake_process_file(input_path, output_path, **kwargs):
        captured["output"] = output_path

    monkeypatch.setattr(watch, "_process_file", fake_process_file)

    processed = watch.process_pending_files(tmp_path)

    assert processed == 1
    assert captured["output"] == tmp_path / "2026-09-22-2253_9_saturn_cropped.ser"


def test_process_pending_reports_eclipse_stats(monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO)
    source = tmp_path / "saturn.ser"
    frame = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(frame, (50, 50), 20, 230, -1)
    _write_ser(source, [frame], 100, 100)
    _age(source)
    diagnostics = (
        EclipseFrameDiagnostic(0, "accepted", 20.0, 180.0, 0.2, 0.5, 90, 100),
    )

    def fake_process_file(input_path, output_path, **kwargs):
        return ProcessOutcome(CropResult(40, 40, 1, 1, diagnostics))

    monkeypatch.setattr(watch, "process_file", fake_process_file)

    processed = watch.process_pending_files(tmp_path, winjupos=False)

    assert processed == 1
    assert "Eclipse circle quality:" in caplog.text


def test_process_pending_can_suppress_eclipse_stats(monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO)
    source = tmp_path / "saturn.ser"
    frame = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(frame, (50, 50), 20, 230, -1)
    _write_ser(source, [frame], 100, 100)
    _age(source)
    diagnostics = (
        EclipseFrameDiagnostic(0, "accepted", 20.0, 180.0, 0.2, 0.5, 90, 100),
    )

    def fake_process_file(input_path, output_path, **kwargs):
        return ProcessOutcome(CropResult(40, 40, 1, 1, diagnostics))

    monkeypatch.setattr(watch, "process_file", fake_process_file)

    processed = watch.process_pending_files(
        tmp_path, winjupos=False, eclipse_stats=False
    )

    assert processed == 1
    assert "Eclipse circle quality:" not in caplog.text


def test_process_pending_logs_incomplete_files(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    source = tmp_path / "saturn.ser"
    frame = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(frame, (50, 50), 20, 230, -1)
    _write_ser(source, [frame], 100, 100)

    processed = watch.process_pending_files(tmp_path, winjupos=False)

    assert processed == 0
    assert "Waiting for" in caplog.text
    assert "modified" in caplog.text
    assert [record.message for record in caplog.records][0].startswith(
        "Waiting for"
    )


def test_consecutive_waiting_logs_share_one_blank_line(
    monkeypatch, tmp_path, caplog
):
    caplog.set_level(logging.INFO)
    source = tmp_path / "saturn.ser"
    frame = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(frame, (50, 50), 20, 230, -1)
    created = False

    def create_file(_seconds):
        nonlocal created
        if not created:
            _write_ser(source, [frame], 100, 100)
            created = True

    monkeypatch.setattr(watch.time, "sleep", create_file)

    watch.watch_directory(tmp_path, max_iterations=3, sleep_seconds=0)

    messages = [record.message for record in caplog.records]
    assert messages[0].startswith("Watching")
    assert messages[1] == ""
    assert messages[2].startswith("Waiting for")
    assert messages[3].startswith("Waiting for")
    assert sum(message == "" for message in messages) == 1


def test_waiting_after_processing_has_a_blank_line(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    complete = tmp_path / "a.ser"
    incomplete = tmp_path / "b.ser"
    frame = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(frame, (50, 50), 20, 230, -1)
    _write_ser(complete, [frame], 100, 100)
    _age(complete)
    _write_ser(incomplete, [frame], 100, 100)

    processed = watch.process_pending_files(tmp_path, winjupos=False)

    messages = [record.message for record in caplog.records]
    assert processed == 1
    assert messages[1].startswith("Processing")
    assert messages[2].startswith("Wrote")
    assert messages[3] == ""
    assert messages[4].startswith("Waiting for")


def test_waiting_after_failure_has_a_blank_line(monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO)
    failing = tmp_path / "a.ser"
    incomplete = tmp_path / "b.ser"
    frame = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(frame, (50, 50), 20, 230, -1)
    _write_ser(failing, [frame], 100, 100)
    _age(failing)
    _write_ser(incomplete, [frame], 100, 100)

    def fail(*_args, **_kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(watch, "process_file", fail)

    processed = watch.process_pending_files(tmp_path, winjupos=False)

    messages = [record.message for record in caplog.records]
    assert processed == 0
    assert messages[1].startswith("Processing")
    assert messages[2].startswith("Failed to process")
    assert messages[3] == ""
    assert messages[4].startswith("Waiting for")


def test_process_pending_skips_existing_outputs(tmp_path):
    source = tmp_path / "saturn.ser"
    output = tmp_path / "saturn_cropped.ser"
    frame = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(frame, (50, 50), 20, 230, -1)
    _write_ser(source, [frame], 100, 100)
    _age(source)
    output.write_bytes(b"already processed")
    _age(output)

    processed = watch.process_pending_files(tmp_path, winjupos=False)

    assert processed == 0
    assert output.read_bytes() == b"already processed"


def test_drop_limit_only_prevents_deleting_the_source(tmp_path, caplog):
    source = tmp_path / "saturn.ser"
    output = tmp_path / "saturn_cropped.ser"
    planet = np.zeros((160, 160), dtype=np.uint8)
    cv2.circle(planet, (80, 80), 30, 230, -1)
    blank = np.zeros_like(planet)
    _write_ser(source, [planet, blank, blank], 160, 160)
    _age(source)

    processed = watch.process_pending_files(
        tmp_path, delete=True, max_dropped_percent=20, winjupos=False
    )

    assert processed == 1
    assert output.exists()
    assert source.exists()
    assert "exceeding the 20% limit" in caplog.text


def test_configurable_drop_limit_allows_deleting_the_source(tmp_path):
    source = tmp_path / "saturn.ser"
    output = tmp_path / "saturn_cropped.ser"
    planet = np.zeros((160, 160), dtype=np.uint8)
    cv2.circle(planet, (80, 80), 30, 230, -1)
    blank = np.zeros_like(planet)
    _write_ser(source, [planet, blank, blank], 160, 160)
    _age(source)

    processed = watch.process_pending_files(
        tmp_path, delete=True, max_dropped_percent=70, winjupos=False
    )

    assert processed == 1
    assert output.exists()
    assert not source.exists()


def test_files_present_at_start_are_not_processed(tmp_path):
    source = tmp_path / "saturn.ser"
    output = tmp_path / "saturn_cropped.ser"
    frame = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(frame, (50, 50), 20, 230, -1)
    _write_ser(source, [frame], 100, 100)
    _age(source)

    processed = watch.process_pending_files(
        tmp_path, existing={str(source.resolve())}, winjupos=False
    )

    assert processed == 0
    assert not output.exists()


def test_symlinks_are_not_processed(tmp_path):
    watched = tmp_path / "watched"
    watched.mkdir()
    target = tmp_path / "target.ser"
    frame = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(frame, (50, 50), 20, 230, -1)
    _write_ser(target, [frame], 100, 100)
    _age(target)
    link = watched / "link.ser"
    link.symlink_to(target)

    processed = watch.process_pending_files(watched, winjupos=False)

    assert processed == 0
    assert not (watched / "link_cropped.ser").exists()


def test_hidden_files_are_not_processed(tmp_path):
    source = tmp_path / ".saturn.ser"
    frame = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(frame, (50, 50), 20, 230, -1)
    _write_ser(source, [frame], 100, 100)
    _age(source)

    processed = watch.process_pending_files(tmp_path, winjupos=False)

    assert processed == 0
    assert not (tmp_path / ".saturn_cropped.ser").exists()


def test_unrecognized_video_extension_is_processed(tmp_path):
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.circle(frame, (50, 50), 20, (230, 230, 230), -1)
    initial = tmp_path / "saturn.avi"
    source = tmp_path / "saturn.mxf"
    _write_video(initial, frame)
    initial.rename(source)
    probe = cv2.VideoCapture(str(source))
    readable = probe.isOpened() and probe.read()[0]
    probe.release()
    if not readable:
        pytest.skip("OpenCV cannot decode the renamed video")
    _age(source)

    processed = watch.process_pending_files(tmp_path, winjupos=False)

    assert processed == 1
    assert (tmp_path / "saturn_cropped.ser").exists()


def test_non_video_files_are_ignored(tmp_path):
    source = tmp_path / "notes.txt"
    source.write_text("not a video")
    _age(source)

    processed = watch.process_pending_files(tmp_path, winjupos=False)

    assert processed == 0
    assert not (tmp_path / "notes_cropped.ser").exists()


def test_text_manifests_are_not_probed_as_video(monkeypatch, tmp_path):
    source = tmp_path / "frames.txt"
    source.write_text("\n".join(f"frame_{index:04d}.tif" for index in range(32)))
    _age(source)
    probed = []

    def fake_video_is_readable(path):
        probed.append(path)
        return True

    monkeypatch.setattr(watch, "_video_is_readable", fake_video_is_readable)

    processed = watch.process_pending_files(tmp_path, winjupos=False)

    assert processed == 0
    assert probed == []
    assert not (tmp_path / "frames_cropped.ser").exists()


def test_cropped_names_are_not_skipped_in_general(tmp_path):
    source = tmp_path / "saturn_cropped.ser"
    output = tmp_path / "saturn_cropped_cropped.ser"
    frame = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(frame, (50, 50), 20, 230, -1)
    _write_ser(source, [frame], 100, 100)
    _age(source)

    processed = watch.process_pending_files(tmp_path, winjupos=False)

    assert processed == 1
    assert output.exists()


def test_outputs_created_by_the_watcher_are_skipped(tmp_path):
    source = tmp_path / "saturn.ser"
    output = tmp_path / "saturn_cropped.ser"
    frame = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(frame, (50, 50), 20, 230, -1)
    _write_ser(source, [frame], 100, 100)
    _age(source)
    created_outputs = set()

    first = watch.process_pending_files(
        tmp_path, created_outputs=created_outputs, winjupos=False
    )
    source.unlink()
    second = watch.process_pending_files(
        tmp_path, created_outputs=created_outputs, winjupos=False
    )

    assert first == 1
    assert second == 0
    assert output.exists()
    assert str(output.resolve()) in created_outputs
    assert not (tmp_path / "saturn_cropped_cropped.ser").exists()


def test_watch_directory_snapshots_existing_files(monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO)
    existing = tmp_path / "existing.ser"
    existing.write_bytes(b"")
    captured = {}

    def fake_process_pending(directory, **kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(watch, "process_pending_files", fake_process_pending)

    watch.watch_directory(tmp_path, max_iterations=1, sleep_seconds=0)

    assert str(existing.resolve()) in captured["existing"]
    assert "Watching" in caplog.text


def test_watch_directory_sleeps_after_every_iteration(monkeypatch, tmp_path):
    results = iter([0, 2, 0])
    sleeps = []
    monkeypatch.setattr(watch, "process_pending_files", lambda *args, **kwargs: next(results))
    monkeypatch.setattr(watch.time, "sleep", sleeps.append)

    watch.watch_directory(tmp_path, max_iterations=3)

    assert sleeps == [watch.SLEEP_SECONDS] * 3


def test_process_pending_skips_gif_files(tmp_path):
    source = tmp_path / "animation.gif"
    source.write_bytes(b"GIF89a")
    _age(source)

    processed = watch.process_pending_files(tmp_path, winjupos=False)

    assert processed == 0
    assert source.exists()
