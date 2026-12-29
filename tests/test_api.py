import io

import pytest
from fastapi.testclient import TestClient

import repomind.api as api
from conftest import SAMPLE_REPO, make_zip
from repomind.config import Config
from repomind.service import RepoMind

FAKE_TOKEN = "github_pat_FAKEtokenForTestsOnly123"


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(api, "mind", RepoMind(Config(embedding_backend="hashing")))
    return TestClient(api.app)


def test_health_and_ui(client):
    assert client.get("/health").json()["status"] == "ok"
    page = client.get("/")
    assert page.status_code == 200
    assert "RepoMind" in page.text
    assert 'type="password"' in page.text  # private-repo token field


def test_upload_chat_and_delete(client):
    files = {"files": ("notes.md", io.BytesIO(
        b"# Notes\n\nThe launch date is 15 March and the venue is Pune.\n"),
        "text/markdown")}
    resp = client.post("/ingest/upload", files=files)
    assert resp.status_code == 200
    source_id = resp.json()["sources"][0]["id"]

    chat = client.post("/chat", json={
        "session_id": "web-1", "message": "When is the launch date?"})
    assert chat.status_code == 200
    body = chat.json()
    assert body["grounded"] and "15 March" in body["answer"]
    assert body["citations"]

    follow = client.post("/chat", json={
        "session_id": "web-1", "message": "And where is it?"})
    assert follow.json()["grounded"]

    assert client.get("/sources").json()["sources"]
    assert client.delete(f"/sources/{source_id}").status_code == 200
    assert client.get("/sources").json()["sources"] == []
    assert client.delete("/sources/nope").status_code == 404


def test_upload_unsupported_type(client):
    files = {"files": ("x.rar", io.BytesIO(b"junk"), "application/octet-stream")}
    assert client.post("/ingest/upload", files=files).status_code == 400


def test_github_ingest_private_with_token_not_echoed(client, monkeypatch):
    seen = {}

    def fake_download(ref, *, token="", fetcher=None, **kwargs):
        from repomind.github_ingest import download_repo

        seen["token"] = token
        return download_repo(
            ref, token=token,
            fetcher=lambda url, headers: (200, make_zip(SAMPLE_REPO)),
            **kwargs,
        )

    monkeypatch.setattr("repomind.service.download_repo", fake_download)
    resp = client.post("/ingest/github", json={
        "url": "https://github.com/owner/secret", "token": FAKE_TOKEN})
    assert resp.status_code == 200
    assert seen["token"] == FAKE_TOKEN
    assert FAKE_TOKEN not in resp.text
    assert FAKE_TOKEN not in client.get("/sources").text
    assert FAKE_TOKEN not in client.get("/health").text


def test_github_ingest_bad_url(client):
    resp = client.post("/ingest/github", json={"url": "not a repo!!"})
    assert resp.status_code == 400
    assert "GitHub" in resp.json()["detail"]
