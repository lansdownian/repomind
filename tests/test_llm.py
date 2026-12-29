"""LLM settings: providers, key secrecy, fallback. All HTTP is mocked."""

import httpx
import pytest
from fastapi.testclient import TestClient

import repomind.api as api
from conftest import SAMPLE_REPO, make_zip
from repomind.config import Config
from repomind.llm import LLMError, build_settings, settings_from_env
from repomind.service import RepoMind

FAKE_KEY = "sk-fake-llm-key-1234567890abcd"


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self):
        return self._payload


def openai_payload(text="LLM answer [source: src/billing.py]"):
    return {"choices": [{"message": {"content": text}}]}


def anthropic_payload(text="Claude answer [source: src/billing.py]"):
    return {"content": [{"type": "text", "text": text}]}


@pytest.fixture()
def calls(monkeypatch):
    seen = []

    def fake_post(url, headers=None, json=None, timeout=None):
        seen.append({"url": url, "headers": headers or {}, "json": json})
        if "anthropic" in url:
            return FakeResponse(200, anthropic_payload())
        return FakeResponse(200, openai_payload())

    monkeypatch.setattr(httpx, "post", fake_post)
    return seen


def _ingest(mind):
    mind.ingest_github(
        "owner/demo", fetcher=lambda url, headers: (200, make_zip(SAMPLE_REPO)))


# -- provider catalogue -----------------------------------------------------

def test_provider_list(mind):
    providers = {p["id"]: p for p in mind.llm_providers()}
    assert list(providers) == ["none", "openai", "anthropic", "sarvam",
                               "gemini", "groq", "openrouter", "ollama",
                               "custom"]
    assert providers["openai"]["default_model"] == "gpt-5-mini"
    assert providers["anthropic"]["models"][0] == "claude-sonnet-5-5"
    assert providers["sarvam"]["default_model"] == "sarvam-105b"
    assert "sarvam-m" not in providers["sarvam"]["models"]
    assert providers["none"]["requires_key"] is False
    assert providers["ollama"]["show_base_url"] is True
    assert all(p["allow_custom_model"] for p in providers.values()
               if p["id"] != "none")


def test_default_is_extractive(mind):
    settings = mind.llm_settings()
    assert settings["provider"] == "none"
    assert settings["key_set"] is False
    assert mind.health()["llm_engine"] == "extractive"


# -- settings set/get/clear + key secrecy -----------------------------------

def test_set_get_clear_never_echoes_key(mind):
    settings = mind.set_llm("openai", api_key=FAKE_KEY)
    assert settings["provider"] == "openai"
    assert settings["model"] == "gpt-5-mini"
    assert settings["key_set"] is True
    assert settings["key_hint"] == "••••abcd"
    assert FAKE_KEY not in str(settings)
    assert FAKE_KEY not in str(mind.llm_settings())
    assert FAKE_KEY not in repr(mind.llm)
    assert FAKE_KEY not in str(mind.health())

    cleared = mind.clear_llm()
    assert cleared["provider"] == "none" and cleared["key_set"] is False
    assert mind.llm.api_key == ""


def test_set_llm_validation(mind):
    with pytest.raises(LLMError, match="Unknown LLM provider"):
        mind.set_llm("nope", api_key=FAKE_KEY)
    with pytest.raises(LLMError, match="needs an API key"):
        mind.set_llm("anthropic")
    with pytest.raises(LLMError, match="model id"):
        mind.set_llm("custom", base_url="https://api.example.com/v1")
    with pytest.raises(LLMError, match="base URL"):
        mind.set_llm("custom", model="some-model")
    with pytest.raises(LLMError, match="http"):
        mind.set_llm("custom", model="m", base_url="api.example.com")
    # Ollama needs no key; custom model ids are accepted anywhere.
    assert mind.set_llm("ollama")["model"] == "llama3.1"
    assert mind.set_llm("groq", model="my-custom-model",
                        api_key=FAKE_KEY)["model"] == "my-custom-model"


def test_changing_model_keeps_held_key(mind):
    mind.set_llm("openai", api_key=FAKE_KEY)
    settings = mind.set_llm("openai", model="gpt-5")  # no key re-entry
    assert settings["model"] == "gpt-5" and settings["key_set"] is True
    # Switching provider without a key does not carry the old key over.
    with pytest.raises(LLMError, match="needs an API key"):
        mind.set_llm("groq")


def test_env_var_defaults(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    settings = settings_from_env(provider_id="anthropic")
    assert settings.model == "claude-sonnet-5-5"
    assert settings.key_source == "env"
    assert FAKE_KEY not in str(settings.to_dict())

    monkeypatch.setenv("REPOMIND_LLM_PROVIDER", "sarvam")
    monkeypatch.setenv("REPOMIND_LLM_MODEL", "sarvam-105b-conversations")
    monkeypatch.setenv("SARVAM_API_KEY", FAKE_KEY)
    mind = RepoMind(Config.from_env())
    assert mind.llm.provider_id == "sarvam"
    assert mind.llm.model == "sarvam-105b-conversations"

    # Legacy: bare OPENAI_API_KEY still enables OpenAI answers.
    for var in ("REPOMIND_LLM_PROVIDER", "REPOMIND_LLM_MODEL"):
        monkeypatch.delenv(var)
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    mind = RepoMind(Config.from_env())
    assert mind.llm.provider_id == "openai"
    assert mind.llm.model == "gpt-5-mini"


# -- provider request shapes --------------------------------------------------

@pytest.mark.parametrize("provider,url,header", [
    ("openai", "https://api.openai.com/v1/chat/completions",
     ("Authorization", f"Bearer {FAKE_KEY}")),
    ("gemini",
     "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
     ("Authorization", f"Bearer {FAKE_KEY}")),
    ("groq", "https://api.groq.com/openai/v1/chat/completions",
     ("Authorization", f"Bearer {FAKE_KEY}")),
    ("openrouter", "https://openrouter.ai/api/v1/chat/completions",
     ("Authorization", f"Bearer {FAKE_KEY}")),
    ("sarvam", "https://api.sarvam.ai/v2/chat/completions",
     ("api-subscription-key", FAKE_KEY)),
])
def test_openai_compatible_shapes(mind, calls, provider, url, header):
    _ingest(mind)
    mind.set_llm(provider, api_key=FAKE_KEY)
    result = mind.chat("s1", "How does the billing module issue refunds?")
    assert result.answer.startswith("LLM answer")
    assert result.engine == mind.llm.engine_label
    assert result.note == ""
    call = calls[-1]
    assert call["url"] == url
    assert call["headers"][header[0]] == header[1]
    assert call["json"]["model"] == mind.llm.model
    assert call["json"]["messages"][0]["role"] == "system"
    assert "billing" in call["json"]["messages"][-1]["content"]


def test_anthropic_shape(mind, calls):
    _ingest(mind)
    mind.set_llm("anthropic", api_key=FAKE_KEY)
    mind.chat("s1", "How does the billing module issue refunds?")
    result = mind.chat("s1", "What about its tests?")
    assert result.answer.startswith("Claude answer")
    assert result.engine == "Anthropic Claude claude-sonnet-5-5"
    call = calls[-1]
    assert call["url"] == "https://api.anthropic.com/v1/messages"
    assert call["headers"]["x-api-key"] == FAKE_KEY
    assert call["headers"]["anthropic-version"] == "2023-06-01"
    assert call["json"]["max_tokens"] == 1024
    assert "cite" in call["json"]["system"].lower()
    assert call["json"]["messages"][0]["role"] == "user"
    # History is included for natural follow-ups.
    roles = [m["role"] for m in call["json"]["messages"]]
    assert roles.count("assistant") == 1


def test_ollama_and_custom_endpoints(mind, calls):
    _ingest(mind)
    mind.set_llm("ollama")  # no key
    mind.chat("s1", "How does the billing module issue refunds?")
    assert calls[-1]["url"] == "http://localhost:11434/v1/chat/completions"
    assert "Authorization" not in calls[-1]["headers"]

    mind.set_llm("custom", model="some-model",
                 base_url="https://api.example.com/v1", api_key=FAKE_KEY)
    mind.chat("s1", "How does the billing module issue refunds?")
    assert calls[-1]["url"] == "https://api.example.com/v1/chat/completions"
    assert calls[-1]["json"]["model"] == "some-model"


# -- test connection + fallback ----------------------------------------------

def test_test_connection(mind, calls):
    assert "Extractive" in mind.test_llm()
    mind.set_llm("openai", api_key=FAKE_KEY)
    assert "Connected to OpenAI gpt-5-mini" in mind.test_llm()
    # Unsaved settings can be tested without changing the default.
    assert "Sarvam" in mind.test_llm("sarvam", api_key=FAKE_KEY)
    assert mind.llm.provider_id == "openai"
    assert FAKE_KEY not in mind.test_llm()


def test_test_connection_failure_is_friendly_and_key_free(mind, monkeypatch):
    monkeypatch.setattr(
        httpx, "post",
        lambda *a, **k: FakeResponse(401, {"error": FAKE_KEY}))
    mind.set_llm("openai", api_key=FAKE_KEY)
    with pytest.raises(LLMError) as exc:
        mind.test_llm()
    assert "rejected the API key" in str(exc.value)
    assert FAKE_KEY not in str(exc.value)


def test_llm_error_falls_back_to_extractive(mind, monkeypatch):
    def boom(*a, **k):
        raise httpx.ConnectError("no route")

    monkeypatch.setattr(httpx, "post", boom)
    _ingest(mind)
    mind.set_llm("anthropic", api_key=FAKE_KEY)
    result = mind.chat("s1", "How does the billing module issue refunds?")
    assert result.grounded
    assert "refund" in result.answer.lower()
    assert result.engine == "extractive"
    assert "Answered extractively" in result.note
    assert FAKE_KEY not in result.note
    assert FAKE_KEY not in result.answer


def test_build_settings_unknown_provider():
    with pytest.raises(LLMError):
        build_settings("wat")


# -- API ----------------------------------------------------------------------

@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(api, "mind",
                        RepoMind(Config(embedding_backend="hashing")))
    return TestClient(api.app)


def test_llm_api_flow(client, calls):
    providers = client.get("/llm/providers").json()["providers"]
    assert len(providers) == 9
    assert client.get("/llm/settings").json()["settings"]["provider"] == "none"

    resp = client.post("/llm/settings", json={
        "provider": "anthropic", "model": "claude-haiku-4-5-20251001",
        "api_key": FAKE_KEY})
    assert resp.status_code == 200
    assert resp.json()["settings"]["key_hint"] == "••••abcd"
    assert FAKE_KEY not in resp.text
    assert FAKE_KEY not in client.get("/llm/settings").text
    assert FAKE_KEY not in client.get("/health").text
    assert client.get("/health").json()["llm_engine"].startswith(
        "Anthropic Claude")

    test = client.post("/llm/test", json={})
    assert test.status_code == 200 and test.json()["ok"] is True
    assert FAKE_KEY not in test.text

    bad = client.post("/llm/settings", json={"provider": "groq"})
    assert bad.status_code == 400
    assert "needs an API key" in bad.json()["detail"]

    cleared = client.delete("/llm/settings")
    assert cleared.json()["settings"]["provider"] == "none"
    assert FAKE_KEY not in cleared.text


def test_llm_api_chat_engine_and_ui(client, calls):
    import io

    client.post("/ingest/upload", files={"files": (
        "notes.md", io.BytesIO(b"# Notes\n\nThe launch date is 15 March.\n"),
        "text/markdown")})
    client.post("/llm/settings", json={"provider": "openai",
                                       "api_key": FAKE_KEY})
    chat = client.post("/chat", json={
        "session_id": "web-1", "message": "When is the launch date?"})
    body = chat.json()
    assert body["engine"] == "OpenAI gpt-5-mini"
    assert body["answer"].startswith("LLM answer")
    assert FAKE_KEY not in chat.text

    page = client.get("/").text
    assert "LLM settings" in page
    assert 'id="llmProvider"' in page and 'id="llmKey"' in page
    assert "Set as default" in page and "Test connection" in page


def test_malformed_proxy_env_still_falls_back(mind, monkeypatch):
    def bad_proxy(*a, **k):
        raise httpx.InvalidURL("Invalid port")

    monkeypatch.setattr(httpx, "post", bad_proxy)
    _ingest(mind)
    mind.set_llm("openai", api_key=FAKE_KEY)
    result = mind.chat("s1", "How does the billing module issue refunds?")
    assert result.engine == "extractive"
    assert "Answered extractively" in result.note
