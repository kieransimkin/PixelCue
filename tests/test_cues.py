"""CUE integration with synthetic evidence only; no real monitor or model downloads."""
import base64
from io import BytesIO
import struct
import sys
import types
from pathlib import Path

import pytest
from pixelcue import cues


@pytest.fixture
def events(monkeypatch):
    seen = []
    monkeypatch.setenv("PIXELCUE_CUES", "1")
    monkeypatch.delenv("PIXELCUE_CUE_PATHS", raising=False)
    monkeypatch.delenv("PIXELCUE_CUE_TEXT", raising=False)
    monkeypatch.delenv("PIXELCUE_CUE_FACES", raising=False)
    vf = types.ModuleType("danceflow_vibeflow")
    vf.__path__ = []
    module = types.ModuleType("danceflow_vibeflow.cues")
    module.publish_cue = lambda **event: seen.append(event) or True
    monkeypatch.setitem(sys.modules, "danceflow_vibeflow", vf)
    monkeypatch.setitem(sys.modules, "danceflow_vibeflow.cues", module)
    return seen


def test_new_inventory_and_cached_tags(events, tmp_path):
    path = tmp_path / "private" / "sample.png"
    cues.file_discovered(path, {"size_bytes": 12, "mime_type": "image/png", "exif": "private"})
    cues.tags_discovered(path, ["blue"], "fixture")
    cues.tags_discovered(path, ["blue"], "fixture", cached=True)
    assert [e["kind"] for e in events] == ["file.discovered", "tags.discovered", "tags.discovered"]
    assert [e["evidence"] for e in events] == ["metadata", "interpretation", "cached"]
    assert all(e["subject"] == "sample.png" for e in events)
    assert "private" not in repr(events)
    cues.file_discovered(path, {"error": "failed"})
    assert len(events) == 3


def test_model_receipts_do_not_copy_raw_outputs(events, monkeypatch):
    analysis = {"source": {"name": "synthetic.png", "dimensions": [32, 24]},
                "measurements": {"colour": {"palette": [{"hex": "#0000ff"}]}},
                "models": [{"name": "ocr", "status": "completed", "result": {"words": [{"text": "SECRET"}]}},
                           {"name": "rtdetr", "status": "completed", "result": {"detections": [{"label": "cup", "score": .9}]}},
                           {"name": "embed", "status": "completed", "result": {"embedding": [1, 2, 3]}},
                           {"name": "failed", "status": "unavailable", "result": {"caption": "not evidence"}}]}
    cues.visual_discovered(analysis)
    assert [e["kind"] for e in events] == ["visual.measurement", "ocr.discovered", "objects.discovered"]
    assert events[0]["evidence"] == "measurement"
    assert events[1]["details"]["word_count"] == 1
    assert "SECRET" not in repr(events) and "embedding" not in repr(events)
    monkeypatch.setenv("PIXELCUE_CUE_TEXT", "1")
    cues.visual_discovered(analysis)
    assert events[-2]["details"]["words"] == ["SECRET"]


def test_face_discoveries_include_exact_vectors_and_crop(events, tmp_path, monkeypatch):
    from PIL import Image
    from pixelcue.face import FaceResult
    source = tmp_path / "fixture.png"
    image = Image.new("RGB", (100, 100), "red")
    image.paste((0, 255, 0), (20, 30, 60, 80))
    image.save(source)
    vector = [0.12345678901234567, -0.2] * 256
    result = FaceResult(str(source), vector, {"embedding_model": "ArcFace", "facial_area": {
        "x": 20, "y": 30, "w": 40, "h": 50}, "gender": "private"}, "private-name")
    cues.face_discovered(source, result)
    cues.face_discovered(source, result, cached=True)
    cues.cluster_discovered(source, 3, result=result, centroid=[0.25, -0.5])
    for event in events:
        preview = event["details"]["face_preview"]
        with Image.open(BytesIO(base64.b64decode(preview["data"]))) as crop:
            assert crop.size == (40, 50)
            r, g, b = crop.getpixel((20, 25))
            assert g > 240 and r < 10 and b < 10
    for event in events[:2]:
        e = event["details"]["face_embedding"]
        assert e["model"] == "ArcFace" and e["role"] == "sample" and e["dimensions"] == 512
        assert list(struct.unpack("<512d", base64.b64decode(e["data"]))) == vector
    assert events[1]["evidence"] == "cached"
    assert events[2]["details"]["member_count"] == 3
    assert events[2]["details"]["face_embedding"]["role"] == "centroid"
    assert struct.unpack("<2d", base64.b64decode(events[2]["details"]["face_embedding"]["data"])) == (0.25, -0.5)
    assert "private-name" not in repr(events) and "gender" not in repr(events)
    monkeypatch.setenv("PIXELCUE_CUE_FACES", "0")
    cues.face_discovered(source, result)
    assert "face_embedding" not in events[-1]["details"] and "face_preview" not in events[-1]["details"]


def test_face_missing_preview_or_vector_does_not_drop_discovery(events, tmp_path):
    from PIL import Image
    from pixelcue.face import FaceResult
    source = tmp_path / "fixture.png"
    Image.new("RGB", (100, 100), "red").save(source)
    result = FaceResult(str(source), [1.0, 2.0], {"embedding_model": "ArcFace", "facial_area": {
        "x": 200, "y": 30, "w": 40, "h": 50}}, None)
    cues.face_discovered(source, result)
    assert "face_embedding" in events[-1]["details"] and "face_preview" not in events[-1]["details"]
    result.embedding[:] = [float("nan")]
    result.attributes["facial_area"]["x"] = 20
    cues.face_discovered(source, result)
    assert "face_embedding" not in events[-1]["details"] and "face_preview" in events[-1]["details"]
    source.unlink()
    cues.face_discovered(source, result)
    assert events[-1]["kind"] == "face.detected" and "face_preview" not in events[-1]["details"]


def test_monitor_failure_does_not_fail_analysis(events, monkeypatch):
    def unavailable(**event):
        raise OSError("private detail")
    monkeypatch.setattr(sys.modules["danceflow_vibeflow.cues"], "publish_cue", unavailable)
    assert not cues.tags_discovered("a.png", ["blue"], "test")
    assert not cues.visual_discovered({"source": None})
    monkeypatch.setenv("PIXELCUE_CUES", "0")
    assert not cues.tags_discovered("a.png", ["blue"], "test")


def test_real_measurement_api_publishes(events, tmp_path):
    from PIL import Image
    from pixelcue.visual_analysis import analyse_image
    from pixelcue.color_tools import sample_colors
    source = tmp_path / "synthetic.png"
    Image.new("RGB", (32, 24), "blue").save(source)
    result = analyse_image(source)
    assert result["measurements"]
    sampled = sample_colors(source, [[0, 0]])
    assert sampled["samples"][0]["hex"] == "#0000FF" or sampled["samples"][0]["hex"] == "#0000ff"
    assert [e["kind"] for e in events] == ["visual.measurement", "colour.sample"]


def test_published_vibeflow_wire_contract(tmp_path, monkeypatch):
    from importlib.metadata import version
    from PIL import Image
    from danceflow_vibeflow import cues as transport
    from pixelcue.face import FaceResult

    assert version("danceflow-vibeflow") == "0.3.0"
    monkeypatch.setenv("PIXELCUE_CUES", "1")
    monkeypatch.delenv("PIXELCUE_CUE_FACES", raising=False)
    seen = []
    def capture(**event):
        seen.append(transport.checked_content(event))
        return True
    monkeypatch.setattr(transport, "publish_cue", capture)
    image = tmp_path / "synthetic.png"
    Image.new("RGB", (24, 24), "blue").save(image)
    vector = [0.125, -0.25]
    result = FaceResult(str(image), vector, {"embedding_model": "fixture",
        "facial_area": {"x": 0, "y": 0, "w": 12, "h": 12}}, None)
    assert cues.face_discovered(image, result)
    assert cues.cluster_discovered(image, 2, result=result, centroid=vector)
    assert [event["producer"] for event in seen] == ["PixelCue", "PixelCue"]
    for event in seen:
        payload = event["details"]["face_embedding"]
        assert struct.unpack("<2d", base64.b64decode(payload["data"])) == tuple(vector)
        assert "face_preview" in event["details"]


def test_disabled_cues_keep_the_producer_socket(monkeypatch):
    from danceflow_vibeflow import moves
    from pixelcue import cues

    calls = []
    monkeypatch.setattr(moves, "ensure_service", lambda **kw: calls.append(kw))
    monkeypatch.setenv("PIXELCUE_CUES", "0")
    monkeypatch.setenv("VIBEFLOW_AUTOSTART", "0")
    cues.start_producer()
    assert not cues.emit("synthetic", "test", "metadata", "not published")
    assert calls == [{"producer": "PixelCue"}]
