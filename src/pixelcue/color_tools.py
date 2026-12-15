"""Model-free source-pixel picking and strict 8-bit sRGB/HEX conversion."""
from __future__ import annotations

import argparse
import json
import re
from typing import Iterable

from PIL import Image

from .visual_analysis import load_source_image


def _byte(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 255:
        raise ValueError(f"{name} must be an integer from 0 to 255")
    return value


def hex_to_rgba(value: str) -> tuple[int, int, int, int]:
    """Read #RGB, #RGBA, #RRGGBB or #RRGGBBAA, with an optional leading #."""
    if not isinstance(value, str):
        raise ValueError("hex must be a string")
    text = value.removeprefix("#")
    if len(text) not in (3, 4, 6, 8) or not re.fullmatch(r"[0-9a-fA-F]+", text):
        raise ValueError("hex must contain 3, 4, 6 or 8 hexadecimal digits")
    if len(text) in (3, 4):
        text = "".join(char * 2 for char in text)
    if len(text) == 6:
        text += "ff"
    return tuple(int(text[index:index + 2], 16) for index in range(0, 8, 2))


def rgb_to_hex(red: int, green: int, blue: int, alpha: int | None = None) -> str:
    values = [_byte(red, "red"), _byte(green, "green"), _byte(blue, "blue")]
    if alpha is not None:
        values.append(_byte(alpha, "alpha"))
    return "#" + "".join(f"{value:02x}" for value in values)


def describe_color(rgba: Iterable[int]) -> dict:
    values = tuple(rgba)
    if len(values) != 4:
        raise ValueError("rgba must contain four integer channels")
    red, green, blue, alpha = values
    hexa = rgb_to_hex(red, green, blue, alpha)
    return {"rgb": [red, green, blue], "rgba": list(values), "hex": hexa[:7],
            "hexa": hexa, "alpha": alpha / 255,
            "css_rgb": f"rgb({red}, {green}, {blue})",
            "css_rgba": f"rgba({red}, {green}, {blue}, {alpha / 255:.6f})"}


def convert_color(*, hex: str | None = None, rgb: Iterable[int] | None = None,
                  alpha: int | None = None) -> dict:
    if (hex is None) == (rgb is None):
        raise ValueError("Supply exactly one of hex or rgb")
    if hex is not None:
        if alpha is not None:
            raise ValueError("For HEX input, include alpha in the HEX value")
        rgba = hex_to_rgba(hex)
    else:
        values = tuple(rgb)
        if len(values) != 3:
            raise ValueError("rgb must contain three integer channels")
        rgba = (*values, 255 if alpha is None else alpha)
    return {"schema": "pixelcue.color/1", "color_space": "8-bit sRGB", **describe_color(rgba)}


class ImageColorSampler:
    """Load once and sample EXIF-oriented, ICC-converted pixels without resizing."""
    def __init__(self, path, *, max_pixels: int = 40_000_000):
        self.image, self.source = load_source_image(path, max_pixels=max_pixels)

    def sample(self, x: int, y: int, *, background: str | None = None) -> dict:
        for value, name, limit in ((x, "x", self.image.width), (y, "y", self.image.height)):
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < limit:
                raise ValueError(f"{name} must be an integer from 0 to {limit - 1}")
        rgba = self.image.getpixel((x, y))
        result = {"x": x, "y": y, **describe_color(rgba)}
        if background is not None:
            matte = hex_to_rgba(background)
            if matte[3] != 255:
                raise ValueError("background must be an opaque HEX colour")
            composited = Image.alpha_composite(Image.new("RGBA", (1, 1), matte),
                                              Image.new("RGBA", (1, 1), rgba)).getpixel((0, 0))
            result["composited"] = {"background": rgb_to_hex(*matte[:3]), **describe_color(composited)}
        return result

    def result(self, points, *, background: str | None = None) -> dict:
        if not isinstance(points, (list, tuple)) or not 1 <= len(points) <= 1024:
            raise ValueError("Supply between 1 and 1024 coordinate pairs")
        samples = []
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError("Each point must be an [x, y] pair")
            samples.append(self.sample(*point, background=background))
        from .cues import colors_discovered
        colors_discovered(self.source, samples)
        return {"schema": "pixelcue.image-colors/1", "source": dict(self.source),
                "coordinate_space": "zero-based EXIF-oriented source pixels; x right, y down",
                "sampling": "decoded 8-bit sRGB pixels; no resize or palette averaging",
                "samples": samples,
                "limits": ["Decoded pixels can differ from file encodings and display appearance.",
                           "Uncomposited RGB under transparent alpha is not visible colour.",
                           "Invalid ICC profiles are explicitly provisional; first frame only."]}

    def close(self):
        self.image.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def sample_colors(path, points, *, background: str | None = None) -> dict:
    with ImageColorSampler(path) as sampler:
        return sampler.result(points, background=background)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pick = commands.add_parser("pick", help="Read exact decoded source pixels")
    pick.add_argument("image")
    pick.add_argument("--at", action="append", required=True, metavar="X,Y")
    pick.add_argument("--background", help="Optional opaque HEX matte, reported separately")
    convert = commands.add_parser("convert", help="Convert strict 8-bit RGB or HEX values")
    inputs = convert.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--hex")
    inputs.add_argument("--rgb", nargs=3, type=int, metavar=("R", "G", "B"))
    convert.add_argument("--alpha", type=int)
    args = parser.parse_args(argv)
    try:
        if args.command == "pick":
            points = [tuple(int(value) for value in point.split(",")) for point in args.at]
            result = sample_colors(args.image, points, background=args.background)
        else:
            result = convert_color(hex=args.hex, rgb=args.rgb, alpha=args.alpha)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
