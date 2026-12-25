import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from pixelcue.ocr_geometry import refine_text_box
from pixelcue.ocr_rapid import MODELS, model_revision


class NeuralOCRGeometryTests(unittest.TestCase):
    def test_uniform_background_refines_to_visible_foreground(self):
        with Image.new("RGB", (50, 50), "white") as image:
            ImageDraw.Draw(image).rectangle((15, 18, 29, 31), fill="black")
            self.assertEqual(refine_text_box(image, [5, 5, 40, 40]), [14, 17, 31, 33])

    def test_no_foreground_or_textured_border_preserves_detector_box(self):
        with Image.new("RGB", (50, 50), "white") as image:
            box = [5, 5, 40, 40]
            self.assertEqual(refine_text_box(image, box), box)
            ImageDraw.Draw(image).line((5, 5, 39, 5), fill="black", width=1)
            self.assertEqual(refine_text_box(image, box), box)

    def test_missing_or_wrong_weights_fail_before_engine_load(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                model_revision(root)
            for name in MODELS:
                (root / name).write_bytes(b"not the approved weights")
            with self.assertRaises(ValueError):
                model_revision(root)


if __name__ == "__main__":
    unittest.main()
