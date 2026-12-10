"""Regression coverage for the cross-platform pytest scratch contract."""

from __future__ import annotations

from pathlib import Path
import tempfile


def test_pytest_temp_root_supports_atomic_io(tmp_path: Path, pytestconfig) -> None:
    marker = tmp_path / "marker.txt"
    renamed = tmp_path / "marker-renamed.txt"
    marker.write_text("pytest-temp-probe", encoding="utf-8")
    assert marker.read_text(encoding="utf-8") == "pytest-temp-probe"
    marker.rename(renamed)
    assert renamed.read_text(encoding="utf-8") == "pytest-temp-probe"
    renamed.unlink()
    assert not renamed.exists()

    # Honour explicit project-local scratch directories as well as the OS
    # default. LOCALAPPDATA is not necessarily the selected TEMP/--basetemp.
    selected_root = pytestconfig.getoption("basetemp") or tempfile.gettempdir()
    assert tmp_path.resolve().is_relative_to(Path(selected_root).resolve())
