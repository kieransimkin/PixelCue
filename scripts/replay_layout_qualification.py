"""Replay the archived Potbot qualification evidence against PixelCue's model API.
Pass the three original evidence ZIPs as arguments. No training or model downloads.
"""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import argparse
import hashlib
import json

from PIL import Image
from pixelcue.layout_specialists import SPECS
from pixelcue.visual_models import run_models


def verify(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    name = next((key for key, spec in SPECS.items() if spec[5] == digest), None)
    if name is None:
        raise ValueError(f"Unrecognised evidence archive: {path.name}")
    with ZipFile(path) as archive:
        cases = json.loads(archive.read("holdout.json"))
        expected = {c["id"]: c["output"] for c in json.loads(archive.read("holdout-journal.json"))}
        if len(cases) != len(expected) or len(cases) != SPECS[name][4]:
            raise ValueError("Holdout count mismatch")
        for case in cases:
            raster = archive.read(case["raster"])
            if hashlib.sha256(raster).hexdigest() != case["raster_sha256"]:
                raise ValueError("Raster hash mismatch")
            with Image.open(BytesIO(raster)) as image:
                source = {"dimensions": list(image.size), "source_mode": image.mode,
                    "alpha": {"nonopaque_fraction": 0}, "frames": 1}
                receipt = run_models(image, [name], {}, source=source)[0]
            gold = expected[case["id"]]
            observed = receipt.get("result", {})
            if {k: observed.get(k) for k in gold} != gold:
                raise ValueError(f"{name}: replay differed for {case['id']}")
        print(f"{name}: {len(cases)}/{len(cases)} exact archived outputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    for archive in parser.parse_args().archives:
        verify(archive)
