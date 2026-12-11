import pytest
from fastapi.testclient import TestClient
from PIL import Image

from pixelcue.server import create_server


def test_color_routes_and_discovery(tmp_path):
    path = tmp_path / 'color.png'
    Image.new('RGB', (2, 2), '#336b87').save(path)
    with TestClient(create_server().http) as client:
        assert client.get('/health').json()['color_tools']['models_required'] is False
        result = client.post('/v1/colors/sample', json={'path': str(path), 'points': [[1, 1]]})
        assert result.status_code == 200
        assert result.json()['samples'][0]['hex'] == '#336b87'
        converted = client.post('/v1/colors/convert', json={'rgb': [51, 107, 135]})
        assert converted.json()['hex'] == '#336b87'
        assert client.post('/v1/colors/convert', json={'hex': '#abc8'}).json()['rgba'] == [170, 187, 204, 136]
        assert client.post('/v1/colors/sample', json={'path': str(path), 'points': [[True, 0]]}).status_code == 422
        assert client.post('/v1/colors/sample', json={'path': str(path), 'points': [[2, 0]]}).status_code == 400
        assert client.post('/v1/colors/convert', json={'rgb': [256, 0, 0]}).status_code == 400
        assert client.post('/v1/colors/convert', json={}).status_code == 400
