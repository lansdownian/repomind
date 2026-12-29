"""Gradio app for a free Hugging Face Spaces demo of RepoMind.

Runs the same service layer as the FastAPI app. The ``spaces`` import is
guarded so this file also runs locally; the @spaces.GPU probe exists
because Hugging Face ZeroGPU refuses to start without a GPU-decorated
function, even though RepoMind itself runs on CPU.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

try:  # Hugging Face ZeroGPU only
    import spaces

    @spaces.GPU
    def _gpu_probe() -> None:  # pragma: no cover
        return None
except Exception:  # local run
    spaces = None  # type: ignore

import gradio as gr

from repomind.documents import DocumentError
from repomind.github_ingest import GitHubError
from repomind.llm import PROVIDERS, PROVIDERS_BY_ID, LLMError
from repomind.service import RepoMind

mind = RepoMind()
SESSION = "gradio-demo"
PROVIDER_CHOICES = [(p.name, p.id) for p in PROVIDERS]


def ingest_repo(url: str, token: str) -> str:
    if not url.strip():
        return "Paste a GitHub repo URL first."
    try:
        source = mind.ingest_github(url.strip(), token=token.strip())
    except GitHubError as exc:
        return f"⚠️ {exc}"
    return (f"✅ Indexed {source.name}: {source.file_count} files, "
            f"{source.chunk_count} chunks. Ask away below!")


def ingest_files(files) -> str:
    if not files:
        return "Choose at least one document."
    done, errors = [], []
    for f in files:
        path = f if isinstance(f, str) else f.name
        name = os.path.basename(path)
        try:
            with open(path, "rb") as fh:
                source = mind.ingest_document(name, fh.read())
            done.append(f"{name} ({source.chunk_count} chunks)")
        except (DocumentError, OSError) as exc:
            errors.append(f"{name}: {exc}")
    msg = "✅ Indexed: " + ", ".join(done) if done else ""
    if errors:
        msg += "\n⚠️ " + "\n".join(errors)
    return msg or "Nothing indexed."


def respond(message: str, history: list) -> str:
    if not message.strip():
        return ""
    result = mind.chat(SESSION, message)
    footer = f"\n\n— via {result.engine}"
    if result.note:
        footer = f"\n\n{result.note}" + footer
    return result.answer + footer


def _settings_line(settings: dict) -> str:
    if settings["provider"] == "none":
        return "Active: extractive (no LLM, no key)"
    line = f"Active: {settings['provider_name']} · {settings['model']}"
    if settings["key_set"]:
        line += f" · key {settings['key_hint']} ({settings['key_source']})"
    return line


def on_provider_change(provider_id: str):
    provider = PROVIDERS_BY_ID[provider_id]
    return (
        gr.update(choices=list(provider.models),
                  value=provider.default_model or None,
                  visible=bool(provider.models)),
        gr.update(visible=provider.kind != "none"),
        gr.update(visible=provider.show_base_url,
                  value=provider.default_base_url),
        provider.note,
    )


def _chosen_model(model: str, custom_model: str) -> str:
    return (custom_model or "").strip() or (model or "")


def save_llm(provider_id, model, custom_model, api_key, base_url):
    try:
        settings = mind.set_llm(
            provider_id, model=_chosen_model(model, custom_model),
            api_key=api_key, base_url=base_url)
    except LLMError as exc:
        return f"⚠️ {exc}", api_key
    # Clear the key field so it doesn't sit in the page.
    return "✅ Saved as default. " + _settings_line(settings), ""


def test_llm(provider_id, model, custom_model, api_key, base_url):
    try:
        return mind.test_llm(
            provider_id, model=_chosen_model(model, custom_model),
            api_key=api_key, base_url=base_url)
    except LLMError as exc:
        return f"⚠️ {exc}"


def clear_llm():
    settings = mind.clear_llm()
    return ("Cleared. " + _settings_line(settings), "none",
            gr.update(choices=[], value=None, visible=False), "", "", "")


with gr.Blocks(title="RepoMind") as demo:
    gr.Markdown(
        "# 🧠 RepoMind\n"
        "Chat with any GitHub repo or your documents (PDF, Word, "
        "PowerPoint, Excel, CSV, text, code). Answers cite their "
        "sources, and the chat remembers the last few messages."
    )
    with gr.Row():
        with gr.Column(scale=1):
            repo_url = gr.Textbox(label="GitHub repo URL",
                                  placeholder="https://github.com/owner/repo")
            token = gr.Textbox(
                label="GitHub token (only for private repos)",
                type="password",
                info="Fine-grained token, read-only Contents. Used only "
                     "for this download — never stored.",
            )
            repo_btn = gr.Button("Ingest repo", variant="primary")
            uploads = gr.File(label="Or upload documents", file_count="multiple")
            upload_btn = gr.Button("Ingest documents")
            status = gr.Textbox(label="Status", interactive=False)
            repo_btn.click(ingest_repo, [repo_url, token], status)
            upload_btn.click(ingest_files, uploads, status)
            with gr.Accordion("⚙️ LLM Settings", open=False):
                llm_provider = gr.Dropdown(
                    label="Provider", choices=PROVIDER_CHOICES,
                    value=mind.llm.provider_id)
                llm_model = gr.Dropdown(
                    label="Model", choices=list(mind.llm.provider.models),
                    value=mind.llm.model or mind.llm.provider.default_model or None,
                    visible=bool(mind.llm.provider.models),
                    allow_custom_value=True)
                llm_custom = gr.Textbox(
                    label="Custom model id (optional, overrides list)",
                    visible=mind.llm.provider.kind != "none")
                llm_key = gr.Textbox(
                    label="API key", type="password",
                    info="Held only in server memory — never stored, "
                         "logged, or shown again. Sent only to the "
                         "provider you pick. On this public demo, prefer "
                         "running RepoMind locally for key use.")
                llm_base = gr.Textbox(
                    label="Base URL", value=mind.llm.base_url,
                    visible=mind.llm.provider.show_base_url)
                llm_note = gr.Markdown(mind.llm.provider.note)
                with gr.Row():
                    llm_save = gr.Button("Set as default", variant="primary")
                    llm_test_btn = gr.Button("Test connection")
                llm_clear = gr.Button("Clear key · use extractive")
                llm_status = gr.Textbox(
                    label="LLM status", interactive=False,
                    value=_settings_line(mind.llm_settings()))
                llm_provider.change(
                    on_provider_change, llm_provider,
                    [llm_model, llm_custom, llm_base, llm_note])
                llm_inputs = [llm_provider, llm_model, llm_custom,
                              llm_key, llm_base]
                llm_save.click(save_llm, llm_inputs, [llm_status, llm_key])
                llm_test_btn.click(test_llm, llm_inputs, llm_status)
                llm_clear.click(
                    clear_llm, None,
                    [llm_status, llm_provider, llm_model, llm_custom,
                     llm_key, llm_base])
        with gr.Column(scale=2):
            gr.ChatInterface(fn=respond, title="Ask RepoMind")

if __name__ == "__main__":
    demo.launch()
