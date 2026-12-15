"""Frozen desktop startup and offline checks of the installed application."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path
import sys


def configure_runtime() -> Path:
    """Give an installed, potentially read-only app its own writable data root."""
    from platformdirs import user_data_dir

    root = Path(user_data_dir("PixelCue", "DanceFlow"))
    root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PIXELCUE_MODELS_DIR", str(root / "models"))
    models = Path(os.environ["PIXELCUE_MODELS_DIR"]).expanduser()
    os.environ.setdefault("HF_HOME", str(models / ".cache" / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(models / ".cache" / "torch"))
    os.environ.setdefault("PIXELCUE_TAGGER_MODEL", "smolvlm-256m")
    bundled_magic = Path(getattr(sys, "_MEIPASS", "")) / "magic.mgc"
    if getattr(sys, "frozen", False) and bundled_magic.is_file():
        os.environ.setdefault("MAGIC", str(bundled_magic))
    if sys.stdout is None or sys.stderr is None:
        log = (root / "desktop.log").open("a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = log
        if sys.stderr is None:
            sys.stderr = log
    return root


def _child_probe(queue):
    from . import __version__
    queue.put(__version__)


def self_test(destination: Path) -> int:
    """Exercise real bundled imports, Qt rendering, media and spawn without weights."""
    from . import __version__
    destination.mkdir(parents=True, exist_ok=True)
    receipt = {"version": __version__, "frozen": bool(getattr(sys, "frozen", False)),
               "checks": [], "status": "failed"}
    try:
        import av
        import cv2
        import magic
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from transformers.models.smolvlm.modeling_smolvlm import SmolVLMForConditionalGeneration
        from thumbmoves.api import get_cached_thumbnail
        from PIL import Image
        from .visual_analysis import analyse_image
        from danceflow_vibeflow.cues import checked_content
        assert checked_content(dict(producer="PixelCue", kind="smoke", subject="synthetic",
                                    evidence="metadata", summary="CUE contract ready", details={}))["producer"] == "PixelCue"
        receipt["checks"].append("bundled VibeFlow CUE contract")

        assert torch.ones(2).sum().item() == 2
        receipt["checks"].append("torch CPU operation and lazy SmolVLM imports")
        image = destination / "synthetic.png"
        Image.new("RGB", (96, 64), "#236d9a").save(image)
        assert magic.from_file(str(image), mime=True) == "image/png"
        library = getattr(magic, "libmagic", getattr(magic, "_libmagic", None))
        receipt["libmagic"] = str(getattr(library, "_name", "unavailable"))
        if getattr(sys, "frozen", False):
            assert library is not None, "libmagic library identity is unavailable"
            assert Path(library._name).resolve().is_relative_to(Path(sys._MEIPASS).resolve()), \
                "libmagic was loaded from the host rather than the application bundle"
        assert analyse_image(image)["measurements"]
        receipt["checks"].append("libmagic, Pillow and PixelCue image measurement")
        context = mp.get_context("spawn")
        queue = context.Queue()
        process = context.Process(target=_child_probe, args=(queue,))
        process.start()
        try:
            assert queue.get(timeout=60) == __version__
            process.join(timeout=15)
            assert process.exitcode == 0
        finally:
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)
            queue.close()
            queue.join_thread()
        receipt["checks"].append("frozen multiprocessing spawn")

        from PySide6.QtCore import QTimer
        from PySide6.QtGui import QFont, QFontDatabase, QFontInfo, QFontMetrics
        from PySide6.QtWidgets import QApplication
        from .gui import MainWindow

        app = QApplication.instance() or QApplication(["PixelCue"])
        app.setApplicationName("PixelCue")
        preferred = {"win32": "Segoe UI", "linux": "DejaVu Sans", "darwin": "Helvetica"}[sys.platform]
        assert preferred in QFontDatabase.families(), f"Native UI font is unavailable: {preferred}"
        app.setFont(QFont(preferred, 10))
        receipt["ui_font"] = QFontInfo(app.font()).family()
        assert QFontMetrics(app.font()).inFontUcs4(ord("A")), "Qt cannot render basic UI text"
        window = MainWindow(startup_model_profile="smolvlm-256m")
        window.resize(1100, 760)
        window.show()
        rendered = []
        capture_errors = []

        def capture():
            try:
                window.color_picker_action.trigger()
                assert len(window.color_picker_windows) == 1
                picker = window.color_picker_windows[0]
                assert picker.load_image(image)
                picker.select_pixel(2, 3)
                picked = picker.current["rgba"]
                assert picked == [35, 109, 154, 255]
                picker.convert_input.setText("#abc8")
                picker.convert_input_value()
                converted = picker.current["rgba"]
                assert converted == [170, 187, 204, 136]
                app.processEvents()
                assert picker.grab().save(str(destination / "color-tools.png"))
                receipt["color_tools"] = {"picked_rgba": picked, "converted_rgba": converted,
                    "menu_triggered": True, "screenshot": "color-tools.png"}
                receipt["checks"].append("installed menu, exact pixel picking and HEX conversion")
                rendered.append(window.grab().save(str(destination / "desktop.png")))
            except Exception as error:
                capture_errors.append(f"{type(error).__name__}: {error}")
            finally:
                window.close()
                app.quit()

        QTimer.singleShot(500, capture)
        QTimer.singleShot(15000, app.quit)
        assert app.exec() == 0
        assert not capture_errors, "; ".join(capture_errors)
        assert rendered == [True], "Qt did not render and save the application window"
        receipt["checks"].append("actual Qt main window and screenshot")
        receipt["status"] = "passed"
    except Exception as error:
        import traceback
        receipt["error"] = f"{type(error).__name__}: {error}"
        receipt["traceback"] = traceback.format_exc()
        traceback.print_exc()
    (destination / "self-test.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return 0 if receipt["status"] == "passed" else 1


def main() -> int:
    # PyInstaller intercepts worker invocations before any GUI or argument parsing.
    mp.freeze_support()
    configure_runtime()
    if len(sys.argv) >= 2 and sys.argv[1] == "--vibeflow":
        from danceflow_vibeflow.moves_tray import main as tray_main
        return tray_main(sys.argv[2:])
    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":
        os.environ["PIXELCUE_CUES"] = "0"
        return self_test(Path(sys.argv[2]).resolve())
    if len(sys.argv) == 2 and sys.argv[1] == "--version":
        from . import __version__
        print(__version__)
        return 0
    from .main import main as gui_main
    return gui_main()
