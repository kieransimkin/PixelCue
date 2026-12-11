"""Build native PixelCue installers and verify the exact installed payloads."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import plistlib
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

from pixelcue_release import version

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "build" / "desktop"
OUTPUT = ROOT / "desktop-dist"
APPIMAGE_URL = "https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage"
APPIMAGE_SHA256 = "ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0"
TARGETS = {("Windows", "AMD64"): "windows-x86_64",
           ("Linux", "x86_64"): "linux-x86_64",
           ("Darwin", "arm64"): "macos-arm64"}


def target(system=None, machine=None):
    identity = (system or platform.system(), machine or platform.machine())
    try:
        return TARGETS[identity]
    except KeyError as error:
        raise ValueError(f"Unsupported desktop build host: {identity}") from error


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def preflight(parent):
    """Probe the exact output parent and leave no temporary data on success."""
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="preflight-", dir=parent) as folder:
        source = Path(folder) / "write"
        source.write_text("PixelCue preflight", encoding="utf-8")
        if source.read_text(encoding="utf-8") != "PixelCue preflight":
            raise OSError("Temporary file readback failed")
        renamed = source.with_name("renamed")
        source.replace(renamed)
        renamed.unlink()


def run(*args, **options):
    print("Running:", *map(str, args), flush=True)
    return subprocess.run(list(map(str, args)), check=True, **options)


def prepare():
    from PIL import Image

    resources = WORK / "resources"
    resources.mkdir(parents=True, exist_ok=True)
    image = Image.open(ROOT / "docs" / "branding" / "logo.png").convert("RGBA")
    # Application icons must be square; retain the complete original artwork.
    canvas = Image.new("RGBA", (1024, 1024))
    image.thumbnail((1024, 1024))
    canvas.alpha_composite(image, ((1024 - image.width) // 2, (1024 - image.height) // 2))
    canvas.save(resources / "PixelCue.ico", sizes=[(s, s) for s in (16, 32, 48, 64, 128, 256)])
    canvas.save(resources / "PixelCue.icns")
    canvas.resize((256, 256)).save(resources / "pixelcue.png")
    shutil.copy2(ROOT / "LICENSE", resources / "LICENSE")
    python_license = Path(sys.base_prefix) / "LICENSE.txt"
    if python_license.is_file():
        shutil.copy2(python_license, resources / "Python-LICENSE.txt")
    dependencies = []
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata["Name"]
        dependencies.append({"name": name, "version": distribution.version})
        for entry in distribution.files or []:
            # Preserve notices shipped by dependency wheels alongside dynamic libraries.
            if entry.name.lower().startswith(("license", "copying", "notice")):
                source = Path(distribution.locate_file(entry))
                if source.is_file():
                    dest = resources / "licenses" / name / str(entry).replace("..", "_")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, dest)
    (resources / "dependencies.json").write_text(
        json.dumps(sorted(dependencies, key=lambda x: x["name"].lower()), indent=2) + "\n", encoding="utf-8")


def magic_environment():
    env = os.environ.copy()
    if platform.system() == "Linux":
        env["PIXELCUE_LIBMAGIC"] = "/usr/lib/x86_64-linux-gnu/libmagic.so.1"
        env["PIXELCUE_MAGIC_DATABASE"] = "/usr/share/misc/magic.mgc"
    elif platform.system() == "Darwin":
        prefix = subprocess.check_output(["brew", "--prefix", "libmagic"], text=True).strip()
        # Match python-magic's lookup name, including on hosts without Homebrew.
        env["PIXELCUE_LIBMAGIC"] = str(Path(prefix) / "lib" / "libmagic.dylib")
        env["PIXELCUE_MAGIC_DATABASE"] = str(Path(prefix) / "share" / "misc" / "magic.mgc")
    for key in ("PIXELCUE_LIBMAGIC", "PIXELCUE_MAGIC_DATABASE"):
        if key in env and not Path(env[key]).is_file():
            raise FileNotFoundError(env[key])
    env["PIXELCUE_BUILD_VERSION"] = version()
    return env


def smoke(command, destination):
    """Use an empty, private data root; never restore a real user's analysis."""
    destination = Path(destination).resolve()
    preflight(destination)
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    env.update(QT_QPA_PLATFORM="offscreen", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PIXELCUE_ANALYSIS_DB=str(destination / "analysis.sqlite3"),
               PIXELCUE_MODELS_DIR=str(destination / "models"),
               HF_HOME=str(destination / "models" / ".cache" / "huggingface"),
               TORCH_HOME=str(destination / "models" / ".cache" / "torch"))
    # Qt's offscreen plugin does not use the native desktop font database.
    font_dir = {"Windows": Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Fonts",
                "Linux": Path("/usr/share/fonts/truetype/dejavu"),
                "Darwin": Path("/System/Library/Fonts")}[platform.system()]
    if not font_dir.is_dir():
        raise FileNotFoundError(f"Native smoke-test font directory is missing: {font_dir}")
    env["QT_QPA_FONTDIR"] = str(font_dir)
    run(*command, "--self-test", destination, env=env, cwd=destination, timeout=240)
    receipt = json.loads((destination / "self-test.json").read_text(encoding="utf-8"))
    if receipt.get("status") != "passed" or receipt.get("version") != version() or not receipt.get("frozen"):
        raise ValueError(f"Installed application did not pass its source-bound frozen check: {receipt}")
    colors = receipt.get("color_tools", {})
    if (colors.get("picked_rgba") != [35, 109, 154, 255] or
            colors.get("converted_rgba") != [170, 187, 204, 136] or
            colors.get("menu_triggered") is not True or
            not (destination / "color-tools.png").is_file()):
        raise ValueError("Installed application did not verify the exact colour picker and converter")


def windows_installer():
    source = WORK / "frozen" / "PixelCue"
    compiler = shutil.which("ISCC.exe") or r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
    run(compiler, f"/DAppVersion={version()}", f"/DSourceDir={source}",
        f"/DOutputDir={OUTPUT}", ROOT / "packaging" / "desktop" / "windows.iss")
    installer = OUTPUT / f"PixelCue-{version()}-windows-x86_64-setup.exe"
    installed = WORK / "installed"
    run(installer, "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/SP-", f"/DIR={installed}")
    try:
        smoke([str(installed / "PixelCue.exe")], WORK / "evidence" / "installed")
    finally:
        run(installed / "unins000.exe", "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART")
    return installer


def linux_appimage():
    appdir = WORK / "PixelCue.AppDir"
    appdir.mkdir(exist_ok=True)
    shutil.copytree(WORK / "frozen" / "PixelCue", appdir / "usr" / "bin", dirs_exist_ok=True)
    for name in ("AppRun", "pixelcue.desktop"):
        shutil.copy2(ROOT / "packaging" / "desktop" / name, appdir / name)
    (appdir / "AppRun").chmod(0o755)
    shutil.copy2(WORK / "resources" / "pixelcue.png", appdir / "pixelcue.png")
    shutil.copy2(appdir / "pixelcue.png", appdir / ".DirIcon")
    tool = WORK / "appimagetool.AppImage"
    urllib.request.urlretrieve(APPIMAGE_URL, tool)
    if sha256(tool) != APPIMAGE_SHA256:
        raise ValueError("AppImage tool checksum mismatch")
    tool.chmod(0o755)
    # Reuse this checksum-pinned tool's own ELF runtime instead of fetching a
    # changing 'continuous' runtime during every build.
    offset = int(subprocess.check_output([str(tool), "--appimage-offset"], text=True).strip())
    runtime = WORK / "appimage-runtime"
    with tool.open("rb") as stream:
        runtime.write_bytes(stream.read(offset))
    env = dict(os.environ, ARCH="x86_64", APPIMAGE_EXTRACT_AND_RUN="1", VERSION=version())
    installer = OUTPUT / f"PixelCue-{version()}-linux-x86_64.AppImage"
    run(tool, "--runtime-file", runtime, "--no-appstream", appdir, installer, env=env)
    installer.chmod(0o755)
    # Exercise the published AppImage itself, including AppRun, without FUSE.
    smoke([str(installer), "--appimage-extract-and-run"], WORK / "evidence" / "appimage")
    return installer


def detach_dmg(mount):
    """Release only our read-only test image, allowing transient OS file handles."""
    for attempt in range(3):
        result = subprocess.run(["hdiutil", "detach", str(mount)], check=False)
        if result.returncode == 0:
            break
        if result.returncode != 16:  # Resource busy; preserve other errors.
            result.check_returncode()
        time.sleep(attempt + 1)
    else:
        run("hdiutil", "detach", "-force", mount)
    info = plistlib.loads(subprocess.check_output(["hdiutil", "info", "-plist"]))
    if any(entity.get("mount-point") == str(mount)
           for image in info.get("images", []) for entity in image.get("system-entities", [])):
        raise RuntimeError("PixelCue test disk image is still mounted")


def macos_dmg():
    stage = WORK / "dmg"
    stage.mkdir(exist_ok=True)
    shutil.copytree(WORK / "frozen" / "PixelCue.app", stage / "PixelCue.app", symlinks=True, dirs_exist_ok=True)
    (stage / "Applications").symlink_to("/Applications", target_is_directory=True)
    installer = OUTPUT / f"PixelCue-{version()}-macos-arm64.dmg"
    run("hdiutil", "create", "-volname", "PixelCue", "-srcfolder", stage,
        "-format", "UDZO", "-ov", installer)
    mount = WORK / "mounted-dmg"
    mount.mkdir(exist_ok=True)
    run("hdiutil", "attach", "-readonly", "-nobrowse", "-mountpoint", mount, installer)
    try:
        executable = mount / "PixelCue.app" / "Contents" / "MacOS" / "PixelCue"
        run("codesign", "--verify", "--deep", "--strict", mount / "PixelCue.app")
        smoke([str(executable)], WORK / "evidence" / "dmg")
    finally:
        detach_dmg(mount)
    return installer


def write_receipt(installer):
    identity = target()
    manifest = {"schema": "pixelcue.desktop-release/1", "version": version(), "target": identity,
                "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "signing": "ad-hoc, not notarized" if identity.startswith("macos") else "unsigned",
                "asset": {"name": installer.name, "sha256": sha256(installer), "bytes": installer.stat().st_size}}
    (OUTPUT / f"desktop-{identity}.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def validate_assets(directory, expected_commit):
    """Validate all three platforms before either registry or GitHub publication."""
    directory = Path(directory)
    manifests = sorted(directory.glob("desktop-*.json"))
    if len(manifests) != len(TARGETS):
        raise ValueError("Exactly three desktop target manifests are required")
    paths, seen = [], set()
    for manifest in manifests:
        value = json.loads(manifest.read_text(encoding="utf-8"))
        identity = value["target"]
        if identity in seen or identity not in TARGETS.values():
            raise ValueError("Duplicate or unknown desktop target")
        seen.add(identity)
        if value["version"] != version() or value["source_commit"] != expected_commit:
            raise ValueError("Desktop version or source commit mismatch")
        suffix = {"windows-x86_64": "-setup.exe", "linux-x86_64": ".AppImage", "macos-arm64": ".dmg"}[identity]
        expected_name = f"PixelCue-{version()}-{identity}{suffix}"
        if value["asset"]["name"] != expected_name:
            raise ValueError("Unexpected desktop asset filename")
        asset = directory / expected_name
        if sha256(asset) != value["asset"]["sha256"] or asset.stat().st_size != value["asset"]["bytes"]:
            raise ValueError("Desktop asset checksum or size mismatch")
        paths.extend([asset, manifest])
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["preflight", "build", "validate"])
    parser.add_argument("--directory", type=Path, default=OUTPUT)
    parser.add_argument("--commit")
    args = parser.parse_args()
    if args.command == "validate":
        if not args.commit:
            parser.error("validate requires --commit")
        paths = validate_assets(args.directory, args.commit)
        (args.directory / "SHA256SUMS-desktop.txt").write_text(
            "".join(f"{sha256(p)}  {p.name}\n" for p in sorted(paths)), encoding="utf-8")
        return
    preflight(WORK)
    preflight(OUTPUT)
    if args.command == "preflight":
        print("PixelCue build directory preflight passed")
        return
    target()
    prepare()
    run(sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
        "--distpath", WORK / "frozen", "--workpath", WORK / "pyinstaller",
        ROOT / "packaging" / "desktop" / "PixelCue.spec", cwd=ROOT, env=magic_environment())
    installer = {"Windows": windows_installer, "Linux": linux_appimage, "Darwin": macos_dmg}[platform.system()]()
    write_receipt(installer)
    print(f"Verified desktop installer: {installer}")


if __name__ == "__main__":
    main()
