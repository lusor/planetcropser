# PlanetCropSer

PlanetCropSer finds the circular limb of a planet, the Sun, or the Moon in SER
recordings and OpenCV-readable video files (including AVI and MP4), then writes
a centered, fixed-size SER crop. Detection uses the visible outer limb, so
partial disks can be handled when enough of that limb is visible. The detector
does not identify which body is in the recording.
For ringed planets, it uses the filled globe to locate the center and, when the
ring structure is distinguishable, includes the detected ring extent in the
crop.

Frames are cropped at their decoded pixel scale; they are never resized. For
SER input, the original header is copied; width, height, and frame count are
updated for the output. Source capture-time fields and timestamps for retained
frames are preserved, while timestamp entries for dropped frames are removed.
Other trailing bytes are retained. For video input, a new SER header and frame
timestamps are created from the decoded frame format and nominal frame rate;
container metadata and audio are not carried over. Target circles or ring edges
clipped by the source frame are dropped. Black padding is added only where the
requested crop margin extends beyond the source frame while the target itself
remains fully visible.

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
```

By default, this writes `input_cropped.ser` beside the input. You can supply a
different `.ser` output path as the second argument. Video formats depend on
the codecs available to OpenCV on your system. The CLI shows frame progress for
detection and SER writing.

Detection uses one strategy for the entire file. The default `blackpoint`
strategy thresholds pixels above 10% of each frame's brightest pixel, then
uses the dominant bright component's bounding box without assuming a particular
shape. It rejects ambiguous detections and frames where the box reaches the
frame edge. The crop width and height are sized independently from the largest
detected box in each dimension. Configure the threshold with
`--blackpoint-percent`; `box` instead uses Otsu thresholding, `bright` uses the
round-object bright-region search, and `circle` uses the Hough circle search:

```bash
planetcropser input.ser --blackpoint-percent 7.5
planetcropser input.ser --strategy box
planetcropser input.mp4 --strategy circle
```

If the selected strategy misses a frame, that frame is dropped and logged; the
program does not switch strategies partway through the file.

For 16-bit SER input, the header byte-order flag is used to read pixel samples
(`0` means little-endian and `1` means big-endian). If that flag is incorrect,
pass `--swap-endianness`; the cropped SER output will contain the corrected
byte-order flag.

The crop is sized from the largest detected disk or ring extent across the
recording, plus 50% margin by default (half the detected radius on each side).
Change this with `--margin`. For difficult recordings, tune the automatic
detector's radius range with `--min-radius` and `--max-radius`.

If automatic detection fails, a target that is fully obscured or has no
recoverable visible limb cannot be located from image data alone.

```bash
planetcropser --help
```

## Development

```bash
python -m pip install -e '.[test]'
pytest
```
