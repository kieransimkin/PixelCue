# Build on the destination OS and architecture; no cross-compilation.
import os
import importlib.metadata
from pathlib import Path
from PyInstaller.compat import is_darwin
from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

root = Path(SPECPATH).resolve().parents[1]
resources = root / "build" / "desktop" / "resources"
datas = [(str(resources), "resources"),
         (str(root / "src/pixelcue/layout_checkpoints"), "pixelcue/layout_checkpoints")]
binaries = []
hidden = (collect_submodules("pixelcue") + collect_submodules("thumbmoves")
          + collect_submodules("danceflow_vibeflow") + collect_submodules("socketio")
          + collect_submodules("engineio") + ["engineio.async_drivers.aiohttp"])
for package in ("transformers", "accelerate", "kernels", "magic", "av"):
    data, binary, modules = collect_all(package)
    datas += data
    binaries += binary
    hidden += modules
for distribution in importlib.metadata.distributions():
    datas += copy_metadata(distribution.metadata["Name"])
if os.environ.get("PIXELCUE_LIBMAGIC"):
    binaries.append((os.environ["PIXELCUE_LIBMAGIC"], "."))
    datas.append((os.environ["PIXELCUE_MAGIC_DATABASE"], "."))

analysis = Analysis(
    [str(root / "packaging" / "desktop" / "entrypoint.py")],
    pathex=[str(root / "src")], binaries=binaries, datas=datas,
    hiddenimports=hidden,
    module_collection_mode={"transformers": "pyz+py"},
    excludes=["tkinter", "matplotlib", "IPython", "tensorflow", "deepface",
              "PyQt5", "PyQt6", "PySide2", "pytest", "notebook"],
    noarchive=False,
)
pyz = PYZ(analysis.pure)
exe = EXE(
    pyz, analysis.scripts, [], exclude_binaries=True, name="PixelCue",
    debug=False, strip=False, upx=False, console=False,
    icon=str(resources / ("PixelCue.icns" if is_darwin else "PixelCue.ico")),
    target_arch="arm64" if is_darwin else None,
)
bundle = COLLECT(exe, analysis.binaries, analysis.datas, strip=False, upx=False, name="PixelCue")
if is_darwin:
    app = BUNDLE(
        bundle, name="PixelCue.app", icon=str(resources / "PixelCue.icns"),
        bundle_identifier="uk.co.kieransimkin.pixelcue",
        info_plist={"CFBundleShortVersionString": os.environ["PIXELCUE_BUILD_VERSION"],
                    "CFBundleVersion": os.environ["PIXELCUE_BUILD_VERSION"],
                    "NSHighResolutionCapable": True},
    )
