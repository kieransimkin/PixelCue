# PixelCue desktop installers

The desktop release pipeline builds the checked-out source with Python 3.13 and
PyInstaller on each native OS. A stable `vX.Y.Z` tag publishes these assets with
the existing Python wheel and source archive:

| System | Release asset | Installation |
| --- | --- | --- |
| Windows x64 | `PixelCue-X.Y.Z-windows-x86_64-setup.exe` | Run the per-user installer; use the Start menu shortcut. |
| Linux x64 | `PixelCue-X.Y.Z-linux-x86_64.AppImage` | `chmod +x` the file, then run it. |
| macOS Apple Silicon | `PixelCue-X.Y.Z-macos-arm64.dmg` | Open the disk image and drag PixelCue to Applications. |

![Diagram of the tested source, native installer builds and checksum publication gate](images/desktop-release-flow.svg)

*Generated process illustration. Download each workflow's evidence artifact for
the actual main-window screenshot, launch receipt and resolved dependency list.*

![PixelCue source application opening with the SmolVLM 256M selection and an empty scan](images/desktop-startup-windows.png)

*Actual 0.9.5 source-app window captured on Windows with Qt's offscreen plugin
and Segoe UI. No media was scanned. Installer-specific screenshots and launch
receipts are retained separately by native CI.*

Desktop builds bundle Python, Qt, CPU PyTorch, the model runtime, media readers,
ThumbMoves, libmagic and its database. They select SmolVLM 256M by default; select
another supported small model from the GUI or use `--model`. Checkpoints are not
included. Tagging downloads the selected model on first use, as in the source app.
Models and their Hugging Face/Torch caches stay in `models/` under the installed
PixelCue application's writable data directory. `PIXELCUE_MODELS_DIR` overrides
that location. The source/uv application's defaults are unchanged.

The installers do not bundle CUDA/JoyCaption NF4, DeepFace/TensorFlow, external RAR
extractors or Tesseract OCR. Use the source installation for those optional routes.
Intel Macs and Windows/Linux ARM are not currently built: the project's Python
3.13 and current PyTorch dependency must have native wheels before adding a target.
Linux builds use Ubuntu 22.04; older glibc systems are not qualified.
macOS builds use the standard `macos-latest` Apple Silicon runner and are checked
on that OS; compatibility with earlier macOS versions is not established by CI.

## Trigger and reproduce a build

Every PixelCue pull request and main-branch CI run calls the same desktop build
workflow as a release. Select **PixelCue desktop installers → Run workflow** for
an additional build without publication. Release builds run on `vX.Y.Z` tags;
ThumbMoves tags keep their separate release process.

On a matching native host with Python 3.13, install the pinned packaging tools,
the local ThumbMoves package and PixelCue's `sequence` extra. Windows needs Inno
Setup 6 (`ISCC.exe`); Linux needs libmagic and desktop-file-utils; macOS needs
Homebrew libmagic and Apple's command-line tools. See
[the executable CI recipe](../.github/workflows/desktop.yml) for exact dependencies.

```bash
python scripts/build_desktop.py preflight
python scripts/build_desktop.py build
```

The preflight writes, reads, atomically renames and cleans up a disposable file
under the actual build/output parents. A permission failure stops the build.
The atomic-I/O regression honours explicit `--basetemp` and `TEMP`/`TMP` roots,
including project-local scratch directories on Windows.
Outputs go to `desktop-dist/`, intermediates to `build/desktop/`. Builds never
download model weights, and native checks force Hugging Face offline mode.

The installed executable supports `--self-test OUTPUT_DIRECTORY`. CI runs it from
the installed Windows payload, the AppImage through its own runtime, or the
read-only mounted DMG. It exercises a real CPU tensor operation, lazy SmolVLM
imports, synthetic PNG decoding/type detection, PixelCue measurements, worker
process spawning and the actual Qt main window, saving `desktop.png` and
`self-test.json`. These checks establish startup and packaging; they do not claim
neural model accuracy, a complete real-media scan, GPU support or Gatekeeper trust.
No video is necessary for this static installer and startup flow.

The check also requires libmagic to load from inside the application bundle and
checks basic text glyph availability. Offscreen screenshots use native OS fonts;
they do not stand in for an attended desktop interaction test. Transformers'
`kernels` dependency data is bundled explicitly: importing the installed lazy
model classes exercises that data path before publication.

## Publication and integrity

All three native jobs and the model-free test/package job must pass before PyPI
or GitHub publication starts. A final gate checks target coverage, source commit,
version, filename, size and SHA-256 for every installer. It seals one global
`SHA256SUMS.txt`, retains platform JSON receipts and publishes the exact same
tested bytes. Dependency licences and the resolved package list are included in
the application resources. The AppImage tool and its reused runtime are bound to
the checksum of official appimagetool 1.9.1, avoiding an unpinned runtime download.

Download the manifest alongside an asset and verify it with `sha256sum --check`
(Linux), `shasum -a 256` (macOS), or `Get-FileHash -Algorithm SHA256` (PowerShell).

## Signing and potential problems

- Windows builds are unsigned. macOS binaries have PyInstaller's local ad-hoc
  signature and are **not notarized**. SmartScreen/Gatekeeper warnings are expected;
  checksums do not establish publisher trust. Developer ID/Windows signing needs
  authorised certificates and a separately configured signing/notarization route.
- If FUSE is unavailable, run the Linux file with `--appimage-extract-and-run`.
  CI checks that route directly.
- macOS may retain transient handles after the mounted app exits. Cleanup retries
  resource-busy unmounts, then force-detaches only this job's read-only test image,
  and verifies it is absent from the mounted-image inventory. Other detach errors
  fail directly.
- A failed native build or launch blocks publication; successful Python packaging
  alone does not qualify the desktop release. Review the retained launch JSON,
  screenshot and PyInstaller warnings before retrying a failed job.
- Keep immutable version tags and published assets. Fix a released defect with a
  fresh version instead of replacing an existing installer.

Build behaviour follows the [PyInstaller platform notes](https://pyinstaller.org/en/stable/feature-notes.html),
[AppDir specification](https://docs.appimage.org/reference/appdir.html) and
[Inno Setup per-user installation setting](https://jrsoftware.org/inno-setup/documentation/topic_setup_privilegesrequired.htm).
