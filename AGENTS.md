# AGENTS.md

## Setup and commands

- Python >= 3.10, `src/` layout, editable install: `python -m pip install -e '.[test]'`
- Tests: `python -m pytest`
- Focused test: `python -m pytest tests/test_ser.py::test_crops_a_bright_object_using_its_box`
- There is no lint, format, typecheck, pre-commit, or CI config; do not invent commands.
- In this workspace the system `python3` has the package and test deps. The local `.venv/` is incomplete (no pytest/deps); don't assume activating it works.

## Architecture

- CLI entrypoints: `planetcropser` -> `planetcropser.cli:main`; `python -m planetcropser` -> `__main__`.
  `cli.main` routes `.ser` input to `processing.crop_ser_file` and all other suffixes to `video.crop_video_file`.
- Both processors are two-pass: detect every frame first via `detection.detect_file_frames`, then re-open the source and write. Crop size depends on the largest fully valid box across the whole recording (fallback boxes marked `estimated` are excluded), so keep the passes aligned.
- Detection thresholds each frame independently at `blackpoint_percent` of that frame's brightest pixel, then takes the dominant 8-connected component. It rejects comparable-area ambiguity, size outliers, and box-size changes relative to the previous frame (`size_change_percent`, default 15% in either direction).
- Frames whose detected box touches any source edge are dropped, unless `keep_all` is enabled. `keep_all` also fills every other rejected frame with a fallback box so the output retains all frames; if no fully valid detection exists, it still raises `ValueError`. Detection only locates a bright object; it never identifies the body.
- Crop width and height are sized independently from the largest detected box in each dimension, times `(1 + margin)`, rounded up, minimum 2; `square=True` uses the larger result for both axes. Source-format video output rounds both dimensions up to even. Each retained frame is centered on its own detection. Frames are never resized; zero padding is added only when the requested crop extends past the source while the target remains fully visible.
- Output defaults to SER. SER input preserves header bytes except width, height, and frame count, retains trailing bytes, and filters the trailing 8-byte-per-frame timestamps to kept frames. Video input creates a new SER header and timestamps from the nominal FPS. With `--source-format`, video input is re-encoded to its source container using the source FPS and best-effort source FOURCC; unsupported source-codec probes are silenced and fall back to `MJPG`/`mp4v`. Other container metadata and audio are dropped because OpenCV cannot copy them. SER input stays SER.
- Writes are atomic: temp file in the destination directory then `os.replace`. Input==output is rejected, and a failed run leaves no output. If no frame is detectable, raise `ValueError` and write nothing.
- CLI validation exits with code 2 via `parser.error`; output must end in `.ser` unless `--source-format` is used, in which case it must match the source extension. `--swap-endianness` is SER-only and requires 16-bit pixels.

## Testing notes

- `tests/fixtures/` contains committed SER frames and a PNG used by detection tests.
- `testfiles/` is gitignored sample media; do not make tests depend on it.
- Video tests synthesize AVI/MP4 clips and `pytest.skip` when the local OpenCV codec is unavailable. Source-format output is tested by decoding the result with OpenCV, not by inspecting container metadata.
- Detection/processing tests monkeypatch `detection.detect_blackpoint_disk` to control geometry.
- Some tests assert exact fixture boxes (e.g. `saturn1_frame1.ser` is `141x62`); threshold or component-logic changes may require intentional test updates.
