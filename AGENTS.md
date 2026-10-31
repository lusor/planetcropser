# AGENTS.md

## Setup and commands

- Python >= 3.10, `src/` layout, editable install: `python -m pip install -e '.[test]'`
- Tests: `python -m pytest`
- Focused test: `python -m pytest tests/test_ser.py::test_crops_a_bright_object_using_its_box`
- There is no lint, format, typecheck, pre-commit, or CI config; do not invent commands.
- In this workspace the system `python3` has the package and test deps. The local `.venv/` is incomplete (no pytest/deps); don't assume activating it works.

## Architecture

- CLI entrypoints: `planetcropser` -> `planetcropser.cli:main`; `python -m planetcropser` -> `__main__`.
  One-shot and watch modes both call `pipeline.process_file`, which routes `.ser` input to `processing.crop_ser_file` and all other suffixes to `video.crop_video_file` and handles optional source deletion; both modes build default output names with `pipeline.output_path_for`. WinJUPOS naming is enabled by default (`--no-winjupos` disables it) and names default outputs `YYYY-MM-DD-HHMM_T_<source stem>_cropped<ext>` (UTC, tenths of a minute; an existing WinJUPOS timestamp is removed from the copied stem). The time is the mid-capture time: an existing WinJUPOS timestamp in the source filename, else a SER header's UTC start (midpoint when trailing frame timestamps are available), else the source mtime; explicit outputs take precedence. Both modes report outcomes through `pipeline.report_outcome` via logging, and share output-extension validation and the default dropped-percent constant.
- Both processors are two-pass: detect every frame first via `detection.detect_file_frames`, then re-open the source and write. Crop size depends on the largest fully valid box across the whole recording (fallback boxes marked `estimated` are excluded), so keep the passes aligned.
- Detection thresholds each frame independently at `blackpoint_percent` of that frame's brightest pixel, then takes the dominant 8-connected component. It rejects comparable-area ambiguity, size outliers, and box-size changes relative to the previous frame (`size_change_percent`, default 15% in either direction).
- Frames whose detected box touches any source edge are dropped, unless `keep_all` is enabled. `keep_all` also fills every other rejected frame with a fallback box so the output retains all frames; if no fully valid detection exists, it still raises `ValueError`. The tool is built for planets, the Sun, and the Moon but also works for any bright object; detection only locates a bright object and never identifies the body.
- Crop width and height are sized independently from the largest detected box in each dimension, times `(1 + margin)`, rounded up, minimum 2; `square=True` uses the larger result for both axes. Source-format video output rounds both dimensions up to even; Bayer SER output also rounds dimensions up to even and aligns crop offsets to even pixels. Each retained frame is centered on its own detection. Frames are never resized; zero padding is added only when the requested crop extends past the source while the target remains fully visible.
- Output defaults to SER. SER input preserves header bytes except width, height, and frame count, accepts only no trailing data or exactly one 8-byte timestamp per frame, and filters those timestamps to kept frames. Video input creates a new SER header and timestamps from the nominal FPS. With `--source-format`, video input is re-encoded to its source container using the source FPS and best-effort source FOURCC; unsupported source-codec probes are silenced and fall back to `MJPG`/`mp4v`. Other container metadata and audio are dropped because OpenCV cannot copy them. SER input stays SER.
- Writes are atomic: temp file in the destination directory then `os.replace`. The output inherits the source file's permissions. Input==output is rejected, and a failed run leaves no output. If no frame is detectable, raise `ValueError` and write nothing.
- CLI validation exits with code 2 via `parser.error`; output must end in `.ser` unless `--source-format` is used, in which case it must match the source extension. `--swap-endianness` is SER-only and requires 16-bit pixels.
- `--watch` polls an input directory non-recursively via `watch.watch_directory`. It snapshots the directory at startup and processes only paths that appear afterwards, regardless of timestamps. A file is processed only after 10 seconds without modification, no process holds it open (Linux `/proc` scan), and format-specific completeness checks pass: SER header/size (frames plus zero or exactly one full timestamp block) and video OpenCV first/last-frame decoding; any non-`.ser` file OpenCV can decode is treated as video regardless of extension. Hidden files, symlinks, outputs written by the watcher, inputs whose output already exists, and already-attempted inputs are skipped; `*_cropped.*` names are not skipped in general. Each scan sleeps 10 seconds at the end of the iteration.
- `--delete` removes the source after successful processing. The output is always written; deletion additionally requires the dropped-frame percentage to be at most `--max-dropped-percent` (default 1), otherwise the source is kept with a warning.

## Testing notes

- `tests/fixtures/` contains committed SER frames and a PNG used by detection tests.
- `testfiles/` is gitignored sample media; do not make tests depend on it.
- Video tests synthesize AVI/MP4 clips and `pytest.skip` when the local OpenCV codec is unavailable. Source-format output is tested by decoding the result with OpenCV, not by inspecting container metadata.
- Detection/processing tests monkeypatch `detection.detect_blackpoint_disk` to control geometry.
- Some tests assert exact fixture boxes (e.g. `saturn1_frame1.ser` is `141x62`); threshold or component-logic changes may require intentional test updates.
