import pytest

from task.embeddings.embeddings_client import DialEmbeddingsClient


class FakeResponse:
    def __init__(self, status_code=200, json_data=None, text=''):
        self.status_code = status_code
        self._json = json_data or {}
        self.text = text

    def json(self):
        return self._json


def test_get_embeddings_success(monkeypatch):
    sample = {
        "data": [
            {"index": 0, "embedding": [1.0, 2.0, 3.0]},
            {"index": 1, "embedding": [4.0, 5.0, 6.0]}
        ]
    }

    def fake_post(url, headers=None, json=None, timeout=None):
        assert headers is not None and "api-key" in headers
        assert json is not None and "input" in json
        return FakeResponse(status_code=200, json_data=sample)

    monkeypatch.setattr("task.embeddings.embeddings_client.requests.post", fake_post)

    client = DialEmbeddingsClient("test-deployment", api_key="test-key")
    result = client.get_embeddings(["a", "b"], dimensions=3)

    assert result[0] == [1.0, 2.0, 3.0]
    assert result[1] == [4.0, 5.0, 6.0]


def test_get_embeddings_http_error(monkeypatch):
    def fake_post(url, headers=None, json=None, timeout=None):
        return FakeResponse(status_code=500, text="server error")

    monkeypatch.setattr("task.embeddings.embeddings_client.requests.post", fake_post)

    client = DialEmbeddingsClient("test-deployment", api_key="test-key")
    with pytest.raises(Exception):
        client.get_embeddings(["a"], dimensions=1)


def test_get_embeddings_missing_data(monkeypatch):
    def fake_post(url, headers=None, json=None, timeout=None):
        return FakeResponse(status_code=200, json_data={})

    monkeypatch.setattr("task.embeddings.embeddings_client.requests.post", fake_post)

    client = DialEmbeddingsClient("test-deployment", api_key="test-key")
    with pytest.raises(ValueError):
        client.get_embeddings(["a"], dimensions=1)
