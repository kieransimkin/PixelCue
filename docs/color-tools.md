# Image colour picker and RGB/HEX conversion

Open a local image, click a pixel and copy its HEX or RGB value. The picker uses
the decoded source pixel, even when the displayed image is much smaller. It does
not average a palette, load a neural model or upload the image.

![PixelCue colour picker showing an actual selected pixel from the synthetic demonstration image](images/color-picker.png)

Actual Qt interface captured by `examples/color_picker_demo.py`. The input is an
original synthetic colour fixture. The screenshot demonstrates selection and
conversion, not model accuracy or a scan of a private photograph.

## Desktop

In the normal PixelCue window, choose **Tools → Image colour picker and RGB/HEX**.
Opening this window does not start a media scan or load a tagging model.

```sh
pixelcue-color-picker artwork.png
# The existing application entry point also accepts this mode:
pixelcue --color-picker artwork.png
# From a source checkout:
python -m pixelcue.color_picker artwork.png
```

Use **Open image**, click within the picture or enter zero-based X/Y coordinates.
Arrow keys move the selected source pixel; Shift moves ten pixels. Letterboxing
does not select a pixel. Copy HEX, HEX with alpha or RGB through the labelled
buttons. The converter accepts `#336b87`, shorthand `#abc8` or `51,107,135`.
Invalid values leave the preceding colour intact and show the input error.

RGB swatches show the stored colour with alpha reported separately. A fully
transparent pixel can contain RGB values that are invisible in the picture.

## Command line and Python

```sh
pixelcue-color pick artwork.png --at 100,200 --at 500,400 --background '#ffffff'
pixelcue-color convert --hex '#abc8'
pixelcue-color convert --rgb 51 107 135 --alpha 128
# Equivalent module invocation:
python -m pixelcue.color_tools convert --hex '#336b87'
```

Commands print JSON. Conversion accepts 3-, 4-, 6- and 8-digit HEX with an
optional leading `#`. RGB and alpha channels are strict integers from 0 to 255.
RGBA HEX stores alpha last. Out-of-range values are rejected, never clamped.

```python
from pixelcue.color_tools import convert_color, sample_colors, ImageColorSampler

print(convert_color(hex="#abc8"))
print(sample_colors("artwork.png", [[100, 200]], background="#ffffff"))

# Reuse a single decoded source for several lookups.
with ImageColorSampler("artwork.png") as sampler:
    print(sampler.sample(100, 200))
```

Each sampling receipt includes the original byte SHA-256, oriented source size,
colour-profile handling, coordinate convention and integer RGBA. Optional matte
compositing is reported separately and does not replace the uncomposited pixel.

## Local HTTP service

`GET /health` advertises `color_tools`. Existing server trust and loopback
deployment requirements apply; these are server-local paths, not public uploads.

```json
POST /v1/colors/sample
{"path":"/local/artwork.png","points":[[100,200]],"background":"#ffffff"}

POST /v1/colors/convert
{"hex":"#abc8"}

POST /v1/colors/convert
{"rgb":[51,107,135],"alpha":128}
```

Sampling accepts 1–1024 coordinate pairs. Invalid shapes/types receive validation
errors; missing files, invalid colours and out-of-image points fail explicitly.
There are no downloads or neural calls in either route.

## Colour and coordinate limits

The shared PixelCue decoder reads a bounded byte snapshot, applies EXIF
orientation, converts supported embedded ICC profiles to sRGB and preserves
alpha. Coordinates address that oriented, unresized raster. Images remain
limited to 128 MiB and 40 million decoded pixels. Only frame zero is sampled.

Values are **decoded 8-bit sRGB**, not necessarily the original compressed or
high-bit-depth channel values. Missing ICC assumes sRGB. Failed or unsupported
ICC conversion is marked provisional in the receipt and interface. Display
profiles, scaling and compositing can make a screen colour look different.
Palette measurements still use their existing bounded analysis raster and matte.

## Reproduce the demonstration

```sh
QT_QPA_PLATFORM=offscreen python examples/color_picker_demo.py
python -m pytest tests/test_color_tools.py tests/test_color_picker.py tests/test_color_api.py tests/test_visual_analysis.py
```

The demonstration exercises actual Qt clicks, source-coordinate selection and
conversion, then saves a screenshot and JSON receipt. A video adds little to
these discrete selection states; the screenshot and runnable example retain
the behaviour without suggesting an animated feature or measured frame cadence.
On a headless host without usable system fonts, add `--font /local/font.ttf` to
the demonstration command. The font is used for the capture and is not packaged.
Linux Qt tests also need system EGL/OpenGL libraries (`libegl1` and `libopengl0`
on Ubuntu). The release test job installs these before importing QtTest.
Native installer checks open the picker from the actual bundled application's
Tools menu, sample the synthetic source pixel, convert shorthand HEX with alpha,
and retain a separate `color-tools.png` capture. Publication requires these
installed-app results on Windows, Linux and macOS alongside the main-window checks.
