import copy
import json

import numpy as np
from PIL import Image
import pytest

from pixelcue import footprint_cli


def receipt(status="completed"):
    return {
        "schema": "pixelcue.foot-placements/1", "status": status,
        "placements": [{
            "frame_index": 12, "frame_number": 13, "timestamp_seconds": 0.5,
            "track_id": "../not-a-path", "foot_id": "left/foot",
            "footprint": {
                "encoding": "rle", "order": "C", "size": [5, 5],
                "counts": [6, 3, 2, 3, 2, 3, 6], "kind": "provided_outline",
                "outline": [[1, 1], [3, 1], [3, 3], [1, 3]],
                "bbox_xyxy": [1, 1, 4, 4], "area_pixels": 9,
            },
        }],
    }


def test_cli_exports_exact_mask_outline_and_atomic_json(tmp_path, monkeypatch):
    expected = receipt()
    calls = []

    def analyse(**kwargs):
        calls.append(kwargs)
        return copy.deepcopy(expected)

    monkeypatch.setattr(footprint_cli, "analyse_foot_placements", analyse)
    output = tmp_path / "receipt.json"
    masks = tmp_path / "masks"
    code = footprint_cli.main([
        "walk.mkv", "--pose-backend", "observations", "--observations-path", "walk.json",
        "--no-camera-motion", "--ground-roi", "[[0,0],[4,0],[4,4],[0,4]]",
        "--output", str(output), "--masks-dir", str(masks),
    ])
    assert code == 0
    result = json.loads(output.read_text())
    assert result["placements"] == expected["placements"]
    assert len(result["exports"]) == 1
    assert calls[0]["pose_backend"] == "observations"
    assert calls[0]["camera_motion"] is False
    assert calls[0]["ground_roi"] == [[0, 0], [4, 0], [4, 4], [0, 4]]
    assert sorted(path.name for path in masks.iterdir()) == [
        "placement-000000-mask.png", "placement-000000-outline.png"]
    with Image.open(masks / "placement-000000-mask.png") as image:
        pixels = np.asarray(image)
        assert image.mode == "L"
        assert pixels.shape == (5, 5)
        assert np.count_nonzero(pixels) == 9
        assert pixels[2, 2] == 255
    with Image.open(masks / "placement-000000-outline.png") as image:
        pixels = np.asarray(image)
        assert np.count_nonzero(pixels) == 8
        assert pixels[2, 2] == 0
    assert not list(tmp_path.glob("pixelcue-*.json"))


def test_cli_keeps_simultaneous_placements_separate(tmp_path):
    result = receipt()
    result["placements"].append(copy.deepcopy(result["placements"][0]))
    result["placements"][1]["foot_id"] = "right"
    exported = footprint_cli.export_masks(result, tmp_path / "masks")
    assert [item["frame_index"] for item in exported] == [12, 12]
    assert exported[0]["mask_path"] != exported[1]["mask_path"]


def test_cli_retains_unavailable_mask_without_losing_other_events(tmp_path, monkeypatch):
    result = receipt("partial")
    missing = copy.deepcopy(result["placements"][0])
    missing.update(foot_id="right", footprint=None,
                   warnings=["Foot silhouette could not be extracted at the selected frame"])
    result["placements"].append(missing)
    monkeypatch.setattr(footprint_cli, "analyse_foot_placements", lambda **kwargs: result)
    output = tmp_path / "result.json"
    masks = tmp_path / "masks"
    assert footprint_cli.main(["walk.mkv", "--output", str(output), "--masks-dir", str(masks)]) == 2
    saved = json.loads(output.read_text())
    assert len(saved["placements"]) == 2
    assert saved["placements"][1]["footprint"] is None
    assert saved["exports"][0]["status"] == "completed"
    assert saved["exports"][1] == {"placement_index": 1, "status": "unavailable"}
    assert len(list(masks.glob("*.png"))) == 2


def test_cli_does_not_mix_existing_masks_or_overwrite_input(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(footprint_cli, "analyse_foot_placements", lambda **kwargs: pytest.fail("must reject before inference"))
    video = tmp_path / "walk.mkv"
    video.write_bytes(b"source")
    assert footprint_cli.main([str(video), "--output", str(video)]) == 1
    assert video.read_bytes() == b"source"
    masks = tmp_path / "masks"
    masks.mkdir()
    (masks / "previous.png").write_bytes(b"existing")
    assert footprint_cli.main([str(video), "--masks-dir", str(masks)]) == 1
    assert (masks / "previous.png").read_bytes() == b"existing"
    assert "must be new or empty" in capsys.readouterr().err
    fresh = tmp_path / "new-masks"
    assert footprint_cli.main([str(video), "--masks-dir", str(fresh),
                               "--output", str(fresh / "placement-000000-mask.png")]) == 1
    assert "must not overwrite a generated" in capsys.readouterr().err
    assert not fresh.exists()


def test_cli_partial_and_unavailable_return_nonzero_receipt(monkeypatch, capsys):
    result = receipt("partial")
    monkeypatch.setattr(footprint_cli, "analyse_foot_placements", lambda **kwargs: result)
    assert footprint_cli.main(["walk.mkv"]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "partial"


def test_cli_separates_backend_logs_from_json(monkeypatch, capsys):
    def analyse(**kwargs):
        print("ONNX backend diagnostic")
        return receipt()

    monkeypatch.setattr(footprint_cli, "analyse_foot_placements", analyse)
    assert footprint_cli.main(["walk.mkv"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["schema"] == "pixelcue.foot-placements/1"
    assert "ONNX backend diagnostic" in captured.err


def test_cli_model_paths_are_named_and_do_not_allow_duplicates(monkeypatch, capsys):
    calls = []

    def analyse(**kwargs):
        calls.append(kwargs)
        return receipt()

    monkeypatch.setattr(footprint_cli, "analyse_foot_placements", analyse)
    assert footprint_cli.main(["walk.mkv", "--model-path", "detector=models/det.onnx",
                               "--model-path", "human_pose=models/human.onnx"]) == 0
    assert calls[0]["model_paths"] == {"detector": "models/det.onnx", "human_pose": "models/human.onnx"}
    capsys.readouterr()
    with pytest.raises(SystemExit):
        footprint_cli.main(["walk.mkv", "--model-path", "detector=a", "--model-path", "detector=b"])


def test_cli_footprint_progress_is_stderr_only(monkeypatch, capsys):
    def analyse(**kwargs):
        before = capsys.readouterr()
        assert "Preparing footprint analysis" in before.err
        kwargs["progress"]("Loading pose backend")
        kwargs["progress"]("Analysing video: 12 frames analysed")
        return receipt()
    monkeypatch.setattr(footprint_cli, "analyse_foot_placements", analyse)
    assert footprint_cli.main(["private-walk.mkv"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["status"] == "completed"
    assert "Loading pose backend" in captured.err
    assert "12 frames analysed" in captured.err
    assert "private-walk" not in captured.err


def test_footprint_heartbeat_stops_on_exit(capsys):
    import time
    with footprint_cli._progress_reporter(interval=0.01) as progress:
        progress("Loading model")
        time.sleep(0.04)
    assert capsys.readouterr().err.count("Loading model") >= 2
    time.sleep(0.03)
    assert not capsys.readouterr().err
