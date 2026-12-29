"""LLM providers + settings: pick a provider/model, bring your own key.

Security model (mirrors the GitHub-token handling): API keys live ONLY in
server memory for the running process. They are never written to disk, the
index, logs, or any API response, and error messages never contain them.
Keys can also come from environment variables for self-hosting; env keys
are read once at startup and likewise never echoed.

No provider SDKs — every provider is called over plain HTTPS with httpx.
Most are OpenAI-compatible chat-completions APIs; Anthropic uses its
Messages API and Sarvam uses its ``api-subscription-key`` header.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

from .models import ChatTurn, RetrievedChunk

SYSTEM_PROMPT = (
    "You are RepoMind, a friendly assistant answering questions about the "
    "user's ingested GitHub repos and documents. Answer ONLY from the "
    "provided context, in a natural conversational tone. Cite sources "
    "inline like [source: path] for every claim you take from the context. "
    "If the context doesn't contain the answer, say so plainly instead of "
    "guessing. Use the conversation history to resolve follow-ups."
)


class LLMError(Exception):
    """Friendly, key-free error from an LLM provider call."""


@dataclass(frozen=True)
class Provider:
    id: str
    name: str
    kind: str  # "none" | "openai" | "anthropic" | "sarvam"
    endpoint: str = ""  # fixed chat endpoint; "" => derive from base_url
    models: tuple[str, ...] = ()
    env_key: str = ""  # env var holding the API key, if any
    requires_key: bool = True
    show_base_url: bool = False
    default_base_url: str = ""
    note: str = ""

    @property
    def default_model(self) -> str:
        return self.models[0] if self.models else ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "models": list(self.models),
            "default_model": self.default_model,
            "requires_key": self.requires_key,
            "show_base_url": self.show_base_url,
            "default_base_url": self.default_base_url,
            "env_key": self.env_key,
            "note": self.note,
            "allow_custom_model": self.kind != "none",
        }


PROVIDERS: tuple[Provider, ...] = (
    Provider(
        id="none",
        name="None — Extractive (no key)",
        kind="none",
        requires_key=False,
        note="Default. Answers quote your sources directly; no API key, "
             "nothing leaves this machine.",
    ),
    Provider(
        id="openai",
        name="OpenAI",
        kind="openai",
        endpoint="https://api.openai.com/v1/chat/completions",
        models=("gpt-5-mini", "gpt-5", "gpt-4o-mini"),
        env_key="OPENAI_API_KEY",
    ),
    Provider(
        id="anthropic",
        name="Anthropic Claude",
        kind="anthropic",
        endpoint="https://api.anthropic.com/v1/messages",
        models=("claude-sonnet-5-5", "claude-haiku-4-5-20251001",
                "claude-opus-4-6"),
        env_key="ANTHROPIC_API_KEY",
    ),
    Provider(
        id="sarvam",
        name="Sarvam AI",
        kind="sarvam",
        endpoint="https://api.sarvam.ai/v2/chat/completions",
        models=("sarvam-105b", "sarvam-105b-conversations"),
        env_key="SARVAM_API_KEY",
        note="Indian-language friendly models from Sarvam AI.",
    ),
    Provider(
        id="gemini",
        name="Google Gemini",
        kind="openai",
        endpoint="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        models=("gemini-2.5-flash", "gemini-2.5-pro"),
        env_key="GEMINI_API_KEY",
    ),
    Provider(
        id="groq",
        name="Groq",
        kind="openai",
        endpoint="https://api.groq.com/openai/v1/chat/completions",
        models=("llama-3.3-70b-versatile", "llama-3.1-8b-instant"),
        env_key="GROQ_API_KEY",
        note="Very fast open-model inference.",
    ),
    Provider(
        id="openrouter",
        name="OpenRouter",
        kind="openai",
        endpoint="https://openrouter.ai/api/v1/chat/completions",
        models=("openai/gpt-5-mini", "anthropic/claude-sonnet-5-5",
                "meta-llama/llama-3.3-70b-instruct"),
        env_key="OPENROUTER_API_KEY",
        note="One key, many models — use a custom model id for any other.",
    ),
    Provider(
        id="ollama",
        name="Ollama (local, no key)",
        kind="openai",
        models=("llama3.1", "qwen2.5", "mistral"),
        requires_key=False,
        show_base_url=True,
        default_base_url="http://localhost:11434/v1",
        note="Runs on your machine via Ollama; no key needed.",
    ),
    Provider(
        id="custom",
        name="Custom OpenAI-compatible",
        kind="openai",
        models=(),
        requires_key=False,
        show_base_url=True,
        note="Any OpenAI-compatible endpoint: give its base URL "
             "(e.g. https://api.example.com/v1), a model id, and a key "
             "if it needs one.",
    ),
)

PROVIDERS_BY_ID = {p.id: p for p in PROVIDERS}


@dataclass
class LLMSettings:
    """Active LLM choice. The key exists only in this in-memory object."""

    provider_id: str = "none"
    model: str = ""
    api_key: str = field(default="", repr=False)
    base_url: str = ""
    key_source: str = ""  # "ui" | "env" | "" (no key)

    @property
    def provider(self) -> Provider:
        return PROVIDERS_BY_ID[self.provider_id]

    @property
    def active(self) -> bool:
        return self.provider.kind != "none"

    @property
    def engine_label(self) -> str:
        if not self.active:
            return "extractive"
        name = self.provider.name.split(" (")[0]
        return f"{name} {self.model}".strip()

    def to_dict(self) -> dict:
        """Safe public view — never includes the key itself."""
        hint = ""
        if self.api_key:
            hint = "••••" + self.api_key[-4:] if len(self.api_key) > 4 else "••••"
        return {
            "provider": self.provider_id,
            "provider_name": self.provider.name,
            "model": self.model,
            "base_url": self.base_url,
            "key_set": bool(self.api_key),
            "key_hint": hint,
            "key_source": self.key_source,
            "engine": self.engine_label,
        }


def _env_key(provider: Provider) -> str:
    return os.getenv(provider.env_key, "") if provider.env_key else ""


def settings_from_env(
    provider_id: str = "",
    model: str = "",
    base_url: str = "",
    legacy_openai_key: str = "",
    legacy_openai_model: str = "",
) -> LLMSettings:
    """Build startup settings from env/config.

    REPOMIND_LLM_PROVIDER / REPOMIND_LLM_MODEL win; a bare OPENAI_API_KEY
    keeps the old behaviour (OpenAI answers) for backwards compatibility.
    Unknown provider ids fall back to extractive rather than crashing.
    """
    provider_id = (provider_id or "").strip().lower()
    if provider_id not in PROVIDERS_BY_ID:
        if legacy_openai_key:
            provider_id = "openai"
            model = model or legacy_openai_model
        else:
            provider_id = "none"
    provider = PROVIDERS_BY_ID[provider_id]
    if provider.kind == "none":
        return LLMSettings()
    key = _env_key(provider) or (legacy_openai_key if provider_id == "openai" else "")
    return LLMSettings(
        provider_id=provider_id,
        model=model or provider.default_model,
        api_key=key,
        base_url=base_url or provider.default_base_url,
        key_source="env" if key else "",
    )


def build_settings(
    provider_id: str,
    model: str = "",
    api_key: Optional[str] = None,
    base_url: str = "",
    current: Optional[LLMSettings] = None,
) -> LLMSettings:
    """Validate a settings change. Raises LLMError with a friendly message.

    Key resolution order: key supplied now > key already held for the same
    provider (so changing only the model doesn't need re-entry) > env var.
    """
    provider_id = (provider_id or "").strip().lower()
    provider = PROVIDERS_BY_ID.get(provider_id)
    if provider is None:
        raise LLMError(
            f"Unknown LLM provider '{provider_id}'. Choose one of: "
            + ", ".join(PROVIDERS_BY_ID)
        )
    if provider.kind == "none":
        return LLMSettings()

    model = (model or "").strip() or provider.default_model
    if not model:
        raise LLMError(f"Enter a model id for {provider.name}.")
    base_url = (base_url or "").strip() or provider.default_base_url
    if provider.show_base_url and not base_url:
        raise LLMError(f"Enter the base URL for {provider.name}.")
    if base_url and not base_url.startswith(("http://", "https://")):
        raise LLMError("Base URL must start with http:// or https://.")

    key = (api_key or "").strip()
    source = "ui" if key else ""
    if not key and current is not None and current.provider_id == provider_id:
        key, source = current.api_key, current.key_source
    if not key:
        key = _env_key(provider)
        source = "env" if key else ""
    if provider.requires_key and not key:
        raise LLMError(
            f"{provider.name} needs an API key — paste one above, or set "
            f"{provider.env_key} in the environment."
        )
    return LLMSettings(provider_id=provider_id, model=model, api_key=key,
                       base_url=base_url, key_source=source)


def _endpoint(settings: LLMSettings) -> str:
    provider = settings.provider
    if provider.endpoint:
        return provider.endpoint
    base = settings.base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def _headers(settings: LLMSettings) -> dict:
    provider = settings.provider
    headers = {"Content-Type": "application/json"}
    if provider.kind == "anthropic":
        headers["x-api-key"] = settings.api_key
        headers["anthropic-version"] = "2023-06-01"
    elif provider.kind == "sarvam":
        headers["api-subscription-key"] = settings.api_key
    elif settings.api_key:
        headers["Authorization"] = f"Bearer {settings.api_key}"
    return headers


def _scrub(text: str, settings: LLMSettings) -> str:
    if settings.api_key and settings.api_key in text:
        text = text.replace(settings.api_key, "••••")
    return text


def _friendly_http_error(status: int, settings: LLMSettings) -> LLMError:
    name = settings.provider.name
    if status in (401, 403):
        msg = (f"{name} rejected the API key (HTTP {status}). Check the key "
               "in LLM Settings — it may be invalid or lack access.")
    elif status == 404:
        msg = (f"{name} returned HTTP 404 — the model "
               f"'{settings.model}' or endpoint may not exist for your key.")
    elif status == 429:
        msg = f"{name} rate-limited the request (HTTP 429). Try again shortly."
    else:
        msg = f"{name} returned HTTP {status}."
    return LLMError(_scrub(msg, settings))


def _post(settings: LLMSettings, payload: dict, timeout: float) -> dict:
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover
        raise LLMError("httpx is not installed; cannot call the LLM.") from exc
    try:
        resp = httpx.post(_endpoint(settings), headers=_headers(settings),
                          json=payload, timeout=timeout)
    except httpx.TimeoutException as exc:
        raise LLMError(
            f"{settings.provider.name} timed out. Check your connection "
            "and try again.") from exc
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        # InvalidURL also covers a malformed proxy env var on the host.
        raise LLMError(
            f"Could not reach {settings.provider.name} "
            f"({type(exc).__name__}). Check the endpoint/connection.") from exc
    if resp.status_code >= 400:
        raise _friendly_http_error(resp.status_code, settings)
    try:
        return resp.json()
    except Exception as exc:
        raise LLMError(
            f"{settings.provider.name} returned an unreadable response.") from exc


def _parse_openai(data: dict, settings: LLMSettings) -> str:
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(
            f"{settings.provider.name} returned no answer text.") from exc
    if isinstance(content, list):  # some providers return content parts
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict))
    text = (content or "").strip()
    if not text:
        raise LLMError(f"{settings.provider.name} returned an empty answer.")
    return text


def _parse_anthropic(data: dict, settings: LLMSettings) -> str:
    blocks = data.get("content") or []
    text = "".join(
        b.get("text", "") for b in blocks
        if isinstance(b, dict) and b.get("type") == "text"
    ).strip()
    if not text:
        raise LLMError(f"{settings.provider.name} returned an empty answer.")
    return text


def _history_messages(history: list[ChatTurn]) -> list[dict]:
    return [
        {"role": t.role if t.role in ("user", "assistant") else "user",
         "content": t.content[:2000]}
        for t in history[-8:]
    ]


def compose_answer(
    settings: LLMSettings,
    *,
    message: str,
    history: list[ChatTurn],
    results: list[RetrievedChunk],
    timeout: float = 60.0,
) -> str:
    """LLM-composed grounded answer. Raises LLMError on any failure."""
    context = "\n\n".join(
        f"{r.chunk.citation}\n{r.chunk.text[:1500]}" for r in results[:5])
    user_msg = f"Context:\n{context}\n\nQuestion: {message}"
    if settings.provider.kind == "anthropic":
        messages = _history_messages(history)
        while messages and messages[0]["role"] != "user":
            messages.pop(0)  # Anthropic requires the first turn to be user
        messages.append({"role": "user", "content": user_msg})
        data = _post(settings, {
            "model": settings.model,
            "max_tokens": 1024,
            "system": SYSTEM_PROMPT,
            "messages": messages,
        }, timeout)
        return _parse_anthropic(data, settings)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += _history_messages(history)
    messages.append({"role": "user", "content": user_msg})
    data = _post(settings, {"model": settings.model, "messages": messages},
                 timeout)
    return _parse_openai(data, settings)


def test_connection(settings: LLMSettings, timeout: float = 30.0) -> str:
    """Tiny ping completion. Returns a success line; raises LLMError."""
    if not settings.active:
        return "Extractive mode is active — no LLM to test."
    if settings.provider.kind == "anthropic":
        data = _post(settings, {
            "model": settings.model,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "Reply with OK."}],
        }, timeout)
        _parse_anthropic(data, settings)
    else:
        data = _post(settings, {
            "model": settings.model,
            "messages": [{"role": "user", "content": "Reply with OK."}],
        }, timeout)
        _parse_openai(data, settings)
    return f"✅ Connected to {settings.engine_label}."
