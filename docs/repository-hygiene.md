# Repository hygiene

The shared implementation was ported from RasterMoves at commit `f7adcefe677c44b139c33326f34b999e7e894513`, following the Potbot and FlowProviders repository fixes. The helper is dependency-free and works without neural models or Qt.

- Git stores LF text; Windows command scripts check out as CRLF. Binary assets, model formats, and artwork retain their bytes. CI checks the actual index and checkout.
- Windows scratch directories inherit the existing parent ACL; no global permission change or protected `mkdir(0700)` workaround. `PIXELCUE_TEMP_ROOT` selects an approved parent. Fresh allocations are preflighted with write, fsync, atomic rename, readback and cleanup.
- Exclusive destination-local staging files retry only actual collisions. Close descriptors before replacement. Cleanup retries transient sharing errors and reports permanent denials. POSIX cleanup pins directory descriptors and never repairs permissions on files or symlinks.
- Pytest owns an isolated per-run temp, fixture and cache tree and restores the original process environment. A caller-provided `--basetemp` is treated as a parent. Linux CI uses short private paths to fit the AF_UNIX limit.
- Archive extraction scratch and installer preflight use the helper. Existing model storage, analysis databases and VibeFlow CUE payloads are not changed.

Run `python scripts/check_checkout.py` on a clean checkout. Run `pwsh -File scripts/Invoke-Tests.ps1 -FullSuite` or select focused paths, including `tests/test_temporary_storage.py`, `tests/test_pytest_temp_isolation.py`, `tests/test_archives.py` and `tests/test_desktop_release.py`. Windows and macOS native behavior is qualified by CI, not inferred from Linux.
