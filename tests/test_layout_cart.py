"""Small untouched synthetic qualification fixtures; no model downloads."""
import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image
from pixelcue.visual_analysis import analyse_image
from pixelcue.visual_batch import analyse_batch
from pixelcue.visual_models import run_models, install_models

FIXTURES = Path(__file__).parent / "fixtures/layout_cart"
CASES = json.loads((FIXTURES / "expected.json").read_text())


@pytest.mark.parametrize("filename", CASES)
def test_single_and_batch_pinned_layout(filename):
    case = CASES[filename]
    path = FIXTURES / filename
    assert hashlib.sha256(path.read_bytes()).hexdigest() == case["sha256"]
    batch = analyse_batch([path], models=[case["name"]], max_edge=1024)
    single = analyse_image(path, models=[case["name"]], max_edge=1024)
    for receipt in (single["models"][0], batch["items"][0]["analysis"]["models"][0]):
        expected = case["output"]
        assert {k: receipt["result"][k] for k in expected} == expected
        assert receipt["status"] == ("abstained" if expected.get("disposition") == "abstain" else "completed")
        assert receipt["resolved_revision"] == receipt["result"]["qualification"]["checkpoint_sha256"]
        assert receipt["device"] == "cpu"


def test_scope_rejects_other_rasters_and_preserves_measurements(tmp_path):
    path = tmp_path / "gradient.png"
    Image.linear_gradient("L").resize((600,400)).convert("RGB").save(path)
    result = analyse_image(path, models=["layout-cart-easy"])
    assert result["measurements"]
    receipt = result["models"][0]
    assert receipt["status"] == "abstained" and receipt["result"]["regions"] == []
    scaled = analyse_image(FIXTURES / "hard-0.png", models=["layout-cart-difficult"], max_edge=400)
    assert scaled["models"][0]["status"] == "abstained"
    default = analyse_image(path)
    assert default["models"] == []


def test_pinned_cpu_only_no_override():
    with Image.open(FIXTURES / "simple-0.png") as image:
        assert run_models(image, ["layout-cart-easy"], {}, device="cuda")[0]["status"] == "unavailable"
        assert run_models(image, ["layout-cart-easy"], {"layout-cart-easy": "other"})[0]["status"] == "unavailable"


def test_native_layout_receipt_uses_existing_rest_route():
    pytest.importorskip("socketio")
    pytest.importorskip("av")
    from fastapi.testclient import TestClient
    from pixelcue.server import create_server
    client = TestClient(create_server().http)
    assert "layout-cart-difficult" in client.get("/health").json()["visual_analysis"]["models"]
    response = client.post("/v1/analysis", json={"path":str(FIXTURES/"hard-0.png"), "models":["layout-cart-difficult"], "max_edge":1024})
    assert response.status_code == 200
    assert response.json()["models"][0]["status"] == "completed"
