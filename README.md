# PlanetCropSer

PlanetCropSer is a planetary imaging tool that finds a bright planet, the Sun,
or the Moon in SER recordings and OpenCV-readable video files (including AVI
and MP4); it also works for any bright object. It writes a centered, fixed-size
crop to SER by default, or back to the source video format with
`--source-format`. Detection thresholds each frame above a percentage of its
brightest pixel and uses the dominant bright component's bounding box, without
assuming a particular shape. The detector does not identify which body is in
the recording.

Frames are cropped at their decoded pixel scale; they are never resized. For
SER input, the original header is copied; width, height, and frame count are
updated for the output. Bayer SER crops are aligned to even dimensions and even
offsets so the Bayer pattern stays intact. Source capture-time fields and
timestamps for retained frames are preserved, while timestamp entries for
dropped frames are removed. SER files may have no trailing data or exactly one
8-byte timestamp per frame; other trailing lengths are rejected. For video input,
the default output is a new SER header and frame timestamps created from the
decoded frame format and nominal frame rate. With `--source-format`, cropped
frames are encoded back into the source container using the source frame rate
and, when OpenCV supports encoding it, the source codec. Video output dimensions
are rounded up to even numbers for codec compatibility. OpenCV does not expose
arbitrary container metadata, so other source metadata and audio are not carried
over. Targets clipped by the source frame are dropped. Black padding is added
only where the requested crop margin extends beyond the source frame while the
target itself remains fully visible.

Frames where no target is detected are omitted from the output and logged as
warnings. If no frame contains a detectable target, processing fails without
writing an output file.

## Install

```bash
python -m pip install -e .
```

## Use

```bash
planetcropser input.ser
planetcropser input.avi
planetcropser input.mp4 custom-output.ser
planetcropser input.mp4 --source-format
planetcropser input.ser --delete
planetcropser input.ser --no-winjupos
```

By default, the output is named after the mid-capture time in WinJUPOS format
(`YYYY-MM-DD-HHMM_T`, UTC, where `T` is tenths of a minute) followed by the
original filename stem and `_cropped`, for example
`2026-09-22-2253_9_saturn_cropped.ser`. The output file inherits the source
file's permissions. You can supply a different `.ser` output path as the second
argument; an explicit output path takes precedence. The capture time comes from
an existing WinJUPOS timestamp in the source filename, otherwise from a SER
header's UTC start time (adjusted to the midpoint when frame timestamps are
available), otherwise from the source file's modification time. Pass
`--no-winjupos` to use `input_cropped.ser` instead. With `--source-format`,
video input keeps the source extension instead of `.ser`, and an explicit output
path must use the source extension. SER input remains SER, so its header
metadata is still preserved. Video output depends on the codecs available to
OpenCV on your system. The CLI shows frame progress for detection and output
writing.

Detection thresholds pixels above 10% of each frame's brightest pixel, then uses
the dominant bright component's bounding box. It rejects ambiguous detections
when two components have comparable area, and frames where the box reaches the
frame edge. The crop width and height are sized independently from the largest
detected box in each dimension, and each retained frame is centered on its own
detection. Pass `--square` to use the larger of those dimensions for both axes.
Configure the threshold with `--blackpoint-percent`. Detection first ignores
components whose area is below `min-size²/4`. Tune detection with `--min-size`
and `--max-size`, which limit the larger bounding-box dimension in pixels, and
`--size-change-percent`, which limits how much the box size may change from one
frame to the next in either direction (default: 15%):

```bash
planetcropser input.ser --blackpoint-percent 7.5
planetcropser input.ser --min-size 20 --max-size 500
planetcropser input.ser --size-change-percent 20
planetcropser input.ser --keep-all
planetcropser input.ser --square
planetcropser input.mp4
```

If detection misses a frame, that frame is dropped and logged. Pass
`--keep-all` to keep every frame instead: clipped frames use their detected
clipped box, frames with a usable rejected candidate use that candidate, and
other frames reuse the previous valid box (or the first valid box for leading
frames). Frames rejected for exceeding `--max-size` or changing size too much
reuse the previous/first valid box size centered on the detected box center.
Crop dimensions are still calculated only from fully valid detections.

For 16-bit SER input, the header byte-order flag is used to read pixel samples
(`0` means little-endian and `1` means big-endian). If that flag is incorrect,
pass `--swap-endianness`; the cropped SER output will contain the corrected
byte-order flag.

The crop is sized from the largest detected box across the recording, plus 50%
margin by default (a quarter of the box size on each side). Change this with
`--margin`.

If automatic detection fails, a target that is not bright enough, is fully
obscured, or is clipped by the frame edge cannot be located from image data
alone.

## Watching a directory

Pass a directory with `--watch` to poll it for new `.ser` and OpenCV-readable
video files. Video inputs are recognized by decoding them with OpenCV, not only
by their extension, so uncommon container extensions work when OpenCV can read
them. Only files that appear after the watcher starts are considered; files
already present at startup are never processed, regardless of their timestamps.
Each new file is processed with the same options and default output name as a
normal run. Hidden files and symlinks are ignored. Outputs written by the
watcher are skipped on later scans, but other `*_cropped.*` files are treated
like any other new input. Inputs whose output already exists are also skipped.

A file is considered complete only when its last modification is at least 10
seconds old and no other process has it open (checked through `/proc` on Linux).
For SER files the header must be valid and the file size must contain every
frame, with either no trailing data or exactly one 8-byte timestamp per frame;
partial frames, partial timestamp blocks, and any other trailing data are
skipped. For video files OpenCV must be able to open the file, decode the first
frame, and, when the frame count is known, decode the last frame.

The watcher scans continuously and sleeps for 10 seconds at the end of every
scan. The output is always written when processing succeeds. Pass `--delete`
to remove each source after successful processing; the source is kept when more
than `--max-dropped-percent` of its frames were dropped (default: 1).

```bash
planetcropser incoming --watch
planetcropser incoming --watch --delete
planetcropser incoming --watch --max-dropped-percent 30
planetcropser incoming --watch --no-winjupos
```

Additional completion checks that could be added later include validating SER
timestamp monotonicity, checking container magic bytes, probing the video frame
count twice for stability, requiring writers to use a `.part`/rename convention,
and checking free disk space before processing.

```bash
planetcropser --help
```

## Development

```bash
python -m pip install -e '.[test]'
pytest
```
