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
from repomind.service import RepoMind

mind = RepoMind()
SESSION = "gradio-demo"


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
    return mind.chat(SESSION, message).answer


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
        with gr.Column(scale=2):
            gr.ChatInterface(fn=respond, title="Ask RepoMind")

if __name__ == "__main__":
    demo.launch()
