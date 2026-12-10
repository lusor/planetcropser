# PlanetCropSer

PlanetCropSer is a planetary imaging tool that finds a bright planet, the Sun,
or the Moon in SER recordings and OpenCV-readable video files (including AVI
and MP4); it also works for any bright object. It writes a centered, fixed-size
crop to SER by default, back to the source video format with
`--source-format`, or to an animated GIF with `--gif`. Detection thresholds each
frame above a percentage of its brightest pixel and uses the dominant bright
component's bounding box, without
assuming a particular shape. The detector does not identify which body is in
the recording.

Frames are cropped at their decoded pixel scale; they are never resized. For
SER input, the original header is copied; width, height, and frame count are
updated for the output. Bayer SER crops are aligned to even dimensions and even
offsets so the Bayer pattern stays intact. Bayer SER frames are debayered before
detection so the bright-object threshold uses color luminance, but crops are
written from the original Bayer pixels. Source capture-time fields and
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

**AI assistance:** This project was built with the help of AI coding assistants.

## Install

Requires Python 3.10 or newer.

```bash
pipx install https://github.com/lusor/planetcropser/archive/refs/tags/v0.1.0.tar.gz
```

Without pipx, install with pip instead:

```bash
python3 -m pip install https://github.com/lusor/planetcropser/archive/refs/tags/v0.1.0.tar.gz
```

On Windows, replace `python3` with `py` in the pip command.

With [uv](https://docs.astral.sh/uv/), `uv tool install <same URL>` does the same.

`planetcropser --version` confirms the install and `planetcropser --help` lists
all options. To update, install the newer release URL the same way. If a module
such as `cv2`, `PIL`, or `tqdm` is reported missing, re-run the install command.

### Running from a git checkout

To keep the program updated with `git pull` instead of reinstalling releases,
install the checkout itself:

```bash
git clone https://github.com/lusor/planetcropser
cd planetcropser
pipx install --editable .
```

Pulled code changes take effect immediately. After a change to the project's
dependencies, run `pipx reinstall planetcropser`; `pipx upgrade` skips editable
installs. With uv, `uv tool install --editable .` does the same.

## Use

```bash
planetcropser input.ser
planetcropser input.avi
planetcropser input.mp4 custom-output.ser
planetcropser input.mp4 --source-format
planetcropser input.ser --delete
planetcropser input.ser --no-winjupos
planetcropser input.ser --gif
planetcropser input.avi --gif animation.gif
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
`--no-winjupos` to use `input_cropped.ser` instead. With `--eclipse`, WinJUPOS
naming is disabled by default unless you explicitly pass `--winjupos`. With
`--source-format`,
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

Pass `--eclipse` when the bright object is partially hidden by a darker object,
such as a lunar or solar eclipse. Box detection is unchanged, but each accepted,
non-clipped box is then searched for the object's circular limb using normalized
local contrast and a robust circle fit. The circle stage does not use
`--blackpoint-percent`, so a bright halo around the object does not break the
fit. Radial edge candidates must have an inner brightness of at least half the
box's 95th-percentile brightness, which rejects dark noise and occluders before
per-angle selection. Circle centers are found independently per frame: the
previous center is mapped through the previous and current boxes, then nearby
ring candidates and the box center are tried. Each center gets a coarse angular
scan and a current-
frame radius cluster; the best two hypotheses are refined with a radius band
around the cluster. Candidate ranking favors contrast and support with a soft
prior toward the expected radius, so a bright halo does not automatically win.
The selected candidate is then refined: if its fitted center is more than
`max(2 px, 3% of the radius)` from the center used for edge sampling, edge
detection and RANSAC are repeated at the fitted center. A final edge scan is
always made at the selected or second-round fitted center to recompute the arc
without changing the circle geometry. The crop is a square centered on the
fitted circle, sized from its diameter plus
the usual `--margin`. Limb evidence is allowed within a fixed 2 px margin around
the detected box, clamped to the frame, so small box shifts do not discard a
visible limb segment. At least 90 degrees of visible arc is required. Arc is
counted from the final edge-candidate angle columns that are inliers to the
fitted circle; every isolated one-degree gap is bridged, while larger gaps are
excluded. No outer-sample visibility test is used. After the
first eligible frame, the circle radius must stay within 3% of the previous
accepted circle, and the visible arc may change by at most
`--size-change-percent` of the previous arc. A circle outside the radius
window is held as a tentative reacquisition and accepted only if the next frame
agrees. If no circle is found in the first eligible frame, processing fails and
writes no output. Later circle failures drop the frame, or with `--keep-all`
reuse the previous circle; a fitted circle with too little arc or a rejected arc
change is kept as an estimated fallback. `--eclipse` works with SER, video, GIF,
and watch modes, cannot be combined with `--square`, and disables WinJUPOS
output naming unless `--winjupos` is explicitly passed.

```bash
planetcropser eclipse.ser --eclipse
planetcropser eclipse.mp4 --eclipse --keep-all
planetcropser eclipse.mp4 --eclipse --no-eclipse-stats
```

After a successful eclipse run in one-shot, watch, or GIF mode, the CLI logs a
circle-quality report based only on accepted circle fits; `--keep-all` estimated
fallbacks are excluded. The report shows radius scatter within 30-degree arc
bins, frame-to-frame radius jitter, phase-aware arc consistency, edge contrast,
and fit residual/inlier quality. Arc consistency uses a 1-degree tolerance and
reports each phase's arc range, its correct-direction steps, and its largest
counter-direction step. Correct-direction steps report median and maximum
degrees plus the corresponding percentage of the previous arc. Ingress is
ordered from maximum to minimum and egress from minimum to maximum, following
the real time progression. Ingress-only and egress-only clips, such as a
recording that captures only part of an eclipse, are reported without assuming
an interior arc minimum. Pass `--no-eclipse-stats` to suppress the report;
`--no-eclipse-stats` requires `--eclipse`.

```text
Eclipse circle quality:
  radius by arc: median 0.2%, worst 0.3% (2 bin(s))
  radius step: MAD 0.53 px, max 1.81 px
  arc: interior minimum
    ingress: max 209.0°, min 168.0°; 0 positive steps
      correct: 5 negative steps; median -2.0° (1.1% of previous arc), max -2.0° (1.0% of previous arc)
    egress: min 168.0°, max 172.0°; 0 negative steps
      correct: 2 positive steps; median +2.0° (1.2% of previous arc), max +2.0° (1.2% of previous arc)
  edge contrast: median 0.865, p10 0.842
  fit: median residual 1.02 px, median inlier ratio 1.000
```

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

## White balance and stretch

White balance and histogram stretch apply to every output mode: SER, source-format
video, and animated GIF. Both are calculated globally across the frames that are
actually written, after cropping, so every written frame shares one gain per
channel and one stretch scale. Black remains 0 and the brightest adjusted pixel
is mapped to `--stretch-percent` of the output range.

`--white-balance` accepts `none`, `gray-world`, `white-patch`, or explicit
red, green, and blue multipliers such as `1.0,0.8,1.2`. Gray-world equalizes the
per-channel means; white-patch equalizes the per-channel maxima (max-RGB).
Multipliers may be zero to suppress a channel, but at least one must be positive
and none may exceed 65535. Explicit multipliers are rejected for mono input.
On mono input the named methods are no-ops.

`--stretch-percent` must be greater than 0 and at most 100. For SER output the
percentage is of the full storage range (255 for 8-bit and 65535 for 16-bit).
Adjusted SER output keeps the source bit depth. For Bayer SER, gains are applied
directly to the raw mosaic samples by color, so the output remains a true Bayer
frame; it is not debayered or re-mosaiced.

Without either option, SER and source-format video are unchanged. If white
balance is active but `--stretch-percent` is omitted, stretch defaults to 100.
An explicit `--white-balance none` does not trigger that implicit stretch. GIF
output keeps its own defaults: stretch 100 and gray-world for Bayer input.

```bash
planetcropser input.ser --white-balance gray-world
planetcropser input.ser --stretch-percent 90
planetcropser input.ser --white-balance 1.0,0.8,1.2 --stretch-percent 95
```

## Animated GIF output

Pass `--gif` to write only an animated GIF instead of SER or source-format video.
The default output is `<input-stem>.gif`; an explicit output path must end in
`.gif`. GIF input files are rejected globally. `--gif` cannot be combined with
`--delete`, `--watch`, `--source-format`, or explicit WinJUPOS naming options.

Detection runs on every source frame first. Dropped frames never enter the GIF,
unless `--keep-all` is used. The remaining frames are sampled evenly to produce
up to `--gif-duration` seconds at `--gif-fps` (defaults: 10 seconds and 10 fps);
if fewer frames remain, all of them are used. Each selected frame is centered on
its own detection using the same crop size as normal output. The GIF overwrites
an existing destination atomically and inherits the source file's permissions.

Bayer SER frames are debayered with bilinear interpolation. The white balance
and stretch described above are computed across the selected GIF frames, and
GIFs use one global 256-color palette.

GIF delays are stored in centiseconds, so the encoded frame rate is
`100 / round(100 / fps)`. For example, 10 fps is exact; 30 fps becomes a 3
centisecond delay and plays at about 33.33 fps. Use a frame rate that divides
100 when exact timing matters.

## Watching a directory

Pass a directory with `--watch` to poll it for new `.ser` and OpenCV-readable
video files. Video inputs are recognized by decoding them with OpenCV, not only
by their extension, so uncommon container extensions work when OpenCV can read
them. Files with an unrecognized extension whose initial content is valid text
are skipped before that probe, because OpenCV can mistake large text files for
text-mode video. Only files that appear after the watcher starts are considered;
files already present at startup are never processed, regardless of their
timestamps.
Each new file is processed with the same options and default output name as a
normal run. Hidden files, symlinks, and `.gif` files are ignored. Outputs
written by the watcher are skipped on later scans, but other `*_cropped.*` files
are treated like any other new input. Inputs whose output already exists are
also skipped.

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
`--max-dropped-percent` requires `--delete`.

```bash
planetcropser incoming --watch
planetcropser incoming --watch --delete
planetcropser incoming --watch --delete --max-dropped-percent 30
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

Install the checkout in editable mode in a virtual environment, including the
test dependencies, so `planetcropser` runs your working tree:

```bash
python3 -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e '.[test]'
python -m pytest
```

With [uv](https://docs.astral.sh/uv/), `uv run --extra test pytest` creates the
environment, installs the test dependencies, and runs the suite in one step.

In a container or sandbox where the host `.venv` cannot run, `scripts/dev-env`
creates a machine-local environment in `~/.cache/planetcropser/venv` and prints
its interpreter; `scripts/dev-env --check` only reports whether one is usable.
