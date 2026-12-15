import pytest


@pytest.fixture(autouse=True)
def isolate_cue_publication(monkeypatch):
    monkeypatch.setenv("PIXELCUE_CUES", "0")
