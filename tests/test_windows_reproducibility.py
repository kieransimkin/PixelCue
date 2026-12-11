"""Regression coverage for the cross-platform pytest scratch contract."""

from __future__ import annotations

from pathlib import Path


def test_pytest_temp_root_supports_atomic_io(tmp_path: Path, tmp_path_factory) -> None:
    marker = tmp_path / "marker.txt"
    renamed = tmp_path / "marker-renamed.txt"
    marker.write_text("pytest-temp-probe", encoding="utf-8")
    assert marker.read_text(encoding="utf-8") == "pytest-temp-probe"
    marker.rename(renamed)
    assert renamed.read_text(encoding="utf-8") == "pytest-temp-probe"
    renamed.unlink()
    assert not renamed.exists()

    # Pytest can also select a root through PYTEST_DEBUG_TEMPROOT or a plugin;
    # its actual factory is authoritative, rather than LOCALAPPDATA/gettempdir.
    assert tmp_path.resolve().is_relative_to(tmp_path_factory.getbasetemp().resolve())
