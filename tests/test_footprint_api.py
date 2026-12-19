import pytest
from fastapi.testclient import TestClient

import pixelcue.server as server


def test_foot_placements_route_preserves_event_list_and_exact_options(monkeypatch):
    calls = []
    events = [
        {"frame_index": 19, "frame_number": 20, "track_id": "person-1", "foot_id": "left"},
        {"frame_index": 19, "frame_number": 20, "track_id": "dog-2", "foot_id": "front_right"},
    ]

    def analyse(**kwargs):
        calls.append(kwargs)
        return {"schema": "pixelcue.foot-placements/1", "status": "completed", "placements": events}

    monkeypatch.setattr(server, "analyse_foot_placements", analyse)
    with TestClient(server.create_server().http) as client:
        discovered = client.get("/health").json()["foot_placements"]
        assert discovered["route"] == "/v1/foot-placements"
        assert discovered["placement_time"] == "final_settled_position"
        assert discovered["downloads_supported"] is False
        response = client.post("/v1/foot-placements", json={
            "path": "walking.mkv", "pose_backend": "observations",
            "observations_path": "walking-observations.json", "start_frame": 12,
            "end_frame": 42, "camera_motion": False,
            "ground_roi": [[0, 50], [120, 50], [120, 80], [0, 80]],
        })
    assert response.status_code == 200
    assert response.json()["placements"] == events
    assert calls[0]["start_frame"] == 12
    assert calls[0]["min_contact_frames"] == 3
    assert calls[0]["camera_motion"] is False
    assert calls[0]["ground_roi"] == [(0, 50), (120, 50), (120, 80), (0, 80)]
    assert calls[0]["model_paths"] == {}


@pytest.mark.parametrize("overrides", [
    {"start_frame": True}, {"end_frame": 2.5}, {"max_frames": 0},
    {"max_frames": 180001}, {"min_contact_frames": 1}, {"max_gap_frames": -1},
    {"max_events": 10001}, {"confidence_threshold": 1.1},
    {"pose_backend": "guessed"}, {"device": "tpu"},
    {"ground_roi": [[0, 0], [1, 1]]}, {"ground_roi": [[-1, 0], [1, 1], [1, 0]]},
    {"allow_download": True}, {"camera_motion": "yes"},
])
def test_foot_placements_route_rejects_invalid_requests(monkeypatch, overrides):
    def unexpected(**kwargs):
        pytest.fail("invalid request reached video analysis")

    monkeypatch.setattr(server, "analyse_foot_placements", unexpected)
    with TestClient(server.create_server().http) as client:
        response = client.post("/v1/foot-placements", json={"path": "walking.mkv", **overrides})
        assert response.status_code == 422


@pytest.mark.parametrize("error, expected", [
    (FileNotFoundError("missing video"), 404),
    (ValueError("sidecar source hash mismatch"), 422),
    (OSError("video decode failed"), 422),
])
def test_foot_placements_route_keeps_errors_distinct(monkeypatch, error, expected):
    def analyse(**kwargs):
        raise error

    monkeypatch.setattr(server, "analyse_foot_placements", analyse)
    with TestClient(server.create_server().http) as client:
        response = client.post("/v1/foot-placements", json={"path": "walking.mkv"})
    assert response.status_code == expected
    assert response.json()["detail"] == str(error)


def test_unavailable_models_are_not_an_empty_success(monkeypatch):
    result = {"schema": "pixelcue.foot-placements/1", "status": "unavailable",
              "placements": [], "diagnostics": ["human_pose model file is missing"]}
    monkeypatch.setattr(server, "analyse_foot_placements", lambda **kwargs: result)
    with TestClient(server.create_server().http) as client:
        response = client.post("/v1/foot-placements", json={"path": "walking.mkv"})
    assert response.status_code == 200
    assert response.json() == result
