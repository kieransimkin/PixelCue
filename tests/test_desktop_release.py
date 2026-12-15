"""Guard release identity, tampering and installed-app runtime behaviour."""
from pathlib import Path
import json
import os
import plistlib
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_desktop as desktop


@pytest.mark.parametrize("system,machine,expected", [
    ("Windows", "AMD64", "windows-x86_64"),
    ("Linux", "x86_64", "linux-x86_64"),
    ("Darwin", "arm64", "macos-arm64"),
])
def test_native_build_architecture(system, machine, expected):
    assert desktop.target(system, machine) == expected


def test_macos_media_wheels_are_constrained_only_for_native_packaging():
    from packaging.requirements import Requirement

    constraints = ROOT / "packaging/desktop/native-constraints.txt"
    requirements = [Requirement(line) for line in constraints.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.lstrip().startswith("#")]
    assert {req.name: str(req.specifier) for req in requirements} == {
        "av": "==19.0.2", "opencv-python-headless": "==4.14.0.94",
    }
    for req in requirements:
        assert req.marker is not None and req.marker.evaluate({"sys_platform": "darwin"})
        assert not req.marker.evaluate({"sys_platform": "win32"})
        assert not req.marker.evaluate({"sys_platform": "linux"})
    workflow = (ROOT / ".github/workflows/desktop.yml").read_text(encoding="utf-8")
    assert "pip install --constraint packaging/desktop/native-constraints.txt '.[sequence]'" in workflow
    assert "python scripts/build_desktop.py build" in workflow
    assert "native-constraints.txt" not in (ROOT / "pyproject.toml").read_text(encoding="utf-8")


def test_unsupported_architecture_is_never_mislabelled():
    with pytest.raises(ValueError, match="Unsupported"):
        desktop.target("Darwin", "x86_64")


def test_preflight_cleans_up_and_propagates_denials(tmp_path, monkeypatch):
    desktop.preflight(tmp_path)
    assert list(tmp_path.iterdir()) == []
    def denied(*args, **kwargs):
        raise PermissionError("temporary-directory access denied")
    monkeypatch.setattr(Path, "replace", denied)
    from pixelcue.temporary import TemporaryStorageError
    with pytest.raises(TemporaryStorageError, match="preflight failed") as caught:
        desktop.preflight(tmp_path)
    assert isinstance(caught.value.__cause__, PermissionError)
    assert "access denied" in str(caught.value.__cause__)
    assert list(tmp_path.iterdir()) == []


def release_fixture(directory):
    current = desktop.version()
    for identity, suffix in [("windows-x86_64", "-setup.exe"),
                             ("linux-x86_64", ".AppImage"), ("macos-arm64", ".dmg")]:
        name = f"PixelCue-{current}-{identity}{suffix}"
        asset = directory / name
        asset.write_bytes(b"synthetic release fixture")
        (directory / f"desktop-{identity}.json").write_text(json.dumps({
            "version": current, "source_commit": "tested-commit", "target": identity,
            "asset": {"name": name, "sha256": desktop.sha256(asset), "bytes": asset.stat().st_size}
        }), encoding="utf-8")


def test_all_native_targets_required_from_same_source(tmp_path):
    release_fixture(tmp_path)
    assert len(desktop.validate_assets(tmp_path, "tested-commit")) == 6
    with pytest.raises(ValueError, match="source commit"):
        desktop.validate_assets(tmp_path, "wrong-commit")
    next(tmp_path.glob("*.dmg")).write_bytes(b"tampered installer")
    with pytest.raises(ValueError, match="checksum or size"):
        desktop.validate_assets(tmp_path, "tested-commit")


def test_missing_platform_stops_publication(tmp_path):
    release_fixture(tmp_path)
    (tmp_path / "desktop-macos-arm64.json").unlink()
    with pytest.raises(ValueError, match="three"):
        desktop.validate_assets(tmp_path, "tested-commit")


def test_asset_path_traversal_is_rejected_before_reading(tmp_path):
    release_fixture(tmp_path)
    manifest = tmp_path / "desktop-linux-x86_64.json"
    value = json.loads(manifest.read_text(encoding="utf-8"))
    value["asset"]["name"] = "../private-file"
    manifest.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="filename"):
        desktop.validate_assets(tmp_path, "tested-commit")


def test_installed_app_uses_writable_owning_data_and_preserves_overrides(tmp_path, monkeypatch):
    from pixelcue.desktop import configure_runtime
    import platformdirs

    monkeypatch.setattr(platformdirs, "user_data_dir", lambda *a: str(tmp_path / "PixelCue"))
    for key in ("PIXELCUE_MODELS_DIR", "HF_HOME", "TORCH_HOME", "PIXELCUE_TAGGER_MODEL"):
        monkeypatch.delenv(key, raising=False)
    root = configure_runtime()
    assert Path(os.environ["PIXELCUE_MODELS_DIR"]) == root / "models"
    assert Path(os.environ["HF_HOME"]).is_relative_to(root / "models")
    assert os.environ["PIXELCUE_TAGGER_MODEL"] == "smolvlm-256m"
    monkeypatch.setenv("PIXELCUE_MODELS_DIR", str(tmp_path / "custom"))
    monkeypatch.setenv("PIXELCUE_TAGGER_MODEL", "joycaption")
    configure_runtime()
    assert os.environ["PIXELCUE_MODELS_DIR"] == str(tmp_path / "custom")
    assert os.environ["PIXELCUE_TAGGER_MODEL"] == "joycaption"


def test_dmg_cleanup_retries_transient_busy_handles(tmp_path, monkeypatch):
    results = iter([16, 16, 0])
    calls = []
    def fake_run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, next(results))
    monkeypatch.setattr(desktop.subprocess, "run", fake_run)
    monkeypatch.setattr(desktop.subprocess, "check_output", lambda *a, **k: plistlib.dumps({"images": []}))
    monkeypatch.setattr(desktop.time, "sleep", lambda delay: None)
    desktop.detach_dmg(tmp_path)
    assert len(calls) == 3
    assert all(command == ["hdiutil", "detach", str(tmp_path)] for command in calls)


def test_dmg_cleanup_preserves_fatal_errors(tmp_path, monkeypatch):
    calls = []
    def fake_run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 1)
    monkeypatch.setattr(desktop.subprocess, "run", fake_run)
    with pytest.raises(subprocess.CalledProcessError):
        desktop.detach_dmg(tmp_path)
    assert len(calls) == 1


def test_dmg_cleanup_verifies_forced_detach(tmp_path, monkeypatch):
    calls = []
    def fake_run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0 if "-force" in command else 16)
    monkeypatch.setattr(desktop.subprocess, "run", fake_run)
    monkeypatch.setattr(desktop.time, "sleep", lambda delay: None)
    monkeypatch.setattr(desktop.subprocess, "check_output", lambda *a, **k: plistlib.dumps({
        "images": [{"system-entities": [{"mount-point": str(tmp_path)}]}]}))
    with pytest.raises(RuntimeError, match="still mounted"):
        desktop.detach_dmg(tmp_path)
    assert calls[-1] == ["hdiutil", "detach", "-force", str(tmp_path)]
