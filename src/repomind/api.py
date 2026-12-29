"""FastAPI app: ingestion + chat API and the single-page web UI."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .documents import DocumentError
from .github_ingest import GitHubError
from .llm import LLMError
from .service import RepoMind

app = FastAPI(title="RepoMind", version="0.1.0")
mind = RepoMind()

_STATIC = Path(__file__).parent / "static" / "index.html"


class GitHubIngestRequest(BaseModel):
    url: str
    # Optional, only needed for private repos. Used for this single
    # download, never stored, logged, or echoed back.
    token: str = ""


class ChatRequest(BaseModel):
    session_id: str = Field(default="default")
    message: str


class LLMSettingsRequest(BaseModel):
    provider: str
    model: str = ""
    # Optional; held in server memory only, never stored/logged/echoed.
    api_key: str = ""
    base_url: str = ""


class LLMTestRequest(BaseModel):
    # All optional: empty body tests the currently saved settings.
    provider: str = ""
    model: str = ""
    api_key: str = ""
    base_url: str = ""


@app.get("/health")
def health() -> dict:
    return mind.health()


@app.post("/ingest/github")
def ingest_github(req: GitHubIngestRequest) -> dict:
    try:
        source = mind.ingest_github(req.url, token=req.token)
    except GitHubError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"source": source.to_dict()}


@app.post("/ingest/upload")
async def ingest_upload(files: list[UploadFile] = File(...)) -> dict:
    ingested, errors = [], []
    for upload in files:
        data = await upload.read()
        try:
            source = mind.ingest_document(upload.filename or "upload", data)
            ingested.append(source.to_dict())
        except DocumentError as exc:
            errors.append({"file": upload.filename, "error": str(exc)})
    if not ingested and errors:
        raise HTTPException(status_code=400, detail=errors[0]["error"])
    return {"sources": ingested, "errors": errors}


@app.get("/sources")
def list_sources() -> dict:
    return {"sources": mind.list_sources()}


@app.delete("/sources/{source_id}")
def delete_source(source_id: str) -> dict:
    if source_id == "all":
        mind.clear_sources()
        return {"cleared": True}
    if not mind.remove_source(source_id):
        raise HTTPException(status_code=404, detail="Source not found.")
    return {"removed": source_id}


@app.post("/chat")
def chat(req: ChatRequest) -> dict:
    try:
        result = mind.chat(req.session_id, req.message)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return result.to_dict()


@app.get("/chat/{session_id}/history")
def chat_history(session_id: str) -> dict:
    return {"history": mind.history(session_id)}


@app.get("/llm/providers")
def llm_providers() -> dict:
    return {"providers": mind.llm_providers()}


@app.get("/llm/settings")
def get_llm_settings() -> dict:
    return {"settings": mind.llm_settings()}


@app.post("/llm/settings")
def set_llm_settings(req: LLMSettingsRequest) -> dict:
    try:
        settings = mind.set_llm(req.provider, model=req.model,
                                api_key=req.api_key, base_url=req.base_url)
    except LLMError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"settings": settings}


@app.post("/llm/test")
def test_llm(req: LLMTestRequest) -> dict:
    try:
        message = mind.test_llm(req.provider, model=req.model,
                                api_key=req.api_key, base_url=req.base_url)
    except LLMError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, "message": message}


@app.delete("/llm/settings")
def clear_llm_settings() -> dict:
    return {"settings": mind.clear_llm()}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _STATIC.read_text(encoding="utf-8")


def main() -> None:  # pragma: no cover
    import os

    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))


if __name__ == "__main__":  # pragma: no cover
    main()
