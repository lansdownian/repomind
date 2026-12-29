"""GitHub repository ingestion (public, or private with a user token).

Security model for private repos:
- The token is supplied per-request (UI password field / API field) or via
  the ``GITHUB_TOKEN`` environment variable for self-hosting.
- It is used only as an ``Authorization`` header for that single download,
  held in memory for the duration of the request.
- It is NEVER stored in the index, sessions, logs, or files, and never
  echoed back in responses or error messages.
- Recommended: a fine-grained personal access token scoped to the one
  repository with read-only "Contents" permission.
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional

# (url, headers) -> (status_code, body_bytes). Injectable for tests.
Fetcher = Callable[[str, dict], "tuple[int, bytes]"]


class GitHubError(ValueError):
    """User-friendly ingestion error (never contains the token)."""


@dataclass
class RepoRef:
    owner: str
    repo: str
    ref: str = ""  # branch/tag/sha, empty = default branch

    @property
    def slug(self) -> str:
        return f"{self.owner}/{self.repo}"

    @property
    def url(self) -> str:
        return f"https://github.com/{self.slug}"


@dataclass
class RepoFile:
    path: str
    text: str


@dataclass
class RepoDownload:
    ref: RepoRef
    files: list[RepoFile] = field(default_factory=list)
    skipped: int = 0
    notes: list[str] = field(default_factory=list)


_URL_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?github\.com[/:]([\w.-]+)/([\w.-]+?)(?:\.git)?"
    r"(?:/tree/([\w./-]+))?/?$"
)
_SHORTHAND_RE = re.compile(r"^([\w.-]+)/([\w.-]+?)(?:\.git)?(?:@([\w./-]+))?$")


def parse_github_url(value: str) -> RepoRef:
    """Accept full URLs, git@ SSH form, or ``owner/repo[@ref]`` shorthand."""
    value = (value or "").strip()
    if value.startswith("git@github.com:"):
        value = "https://github.com/" + value[len("git@github.com:"):]
    m = _URL_RE.match(value) or _SHORTHAND_RE.match(value)
    if not m:
        raise GitHubError(
            "That doesn't look like a GitHub repository. Paste a URL like "
            "https://github.com/owner/repo (or just owner/repo)."
        )
    owner, repo, ref = m.group(1), m.group(2), m.group(3) or ""
    return RepoRef(owner=owner, repo=repo, ref=ref)


SKIP_DIRS = {
    ".git", "node_modules", "dist", "build", "out", "target", "vendor",
    "__pycache__", ".venv", "venv", ".next", ".nuxt", "coverage",
    ".idea", ".vscode", "Pods", "DerivedData", ".terraform",
}
SKIP_FILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",
    "Pipfile.lock", "Cargo.lock", "composer.lock", "Gemfile.lock",
    "go.sum", ".DS_Store",
}
BINARY_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".svg", ".pdf",
    ".zip", ".gz", ".tar", ".bz2", ".xz", ".7z", ".rar", ".exe", ".dll",
    ".so", ".dylib", ".class", ".jar", ".war", ".pyc", ".woff", ".woff2",
    ".ttf", ".otf", ".eot", ".mp3", ".mp4", ".mov", ".avi", ".wav",
    ".bin", ".dat", ".db", ".sqlite", ".parquet", ".npy", ".npz", ".pt",
    ".pth", ".onnx", ".h5", ".pkl", ".pickle", ".docx", ".xlsx", ".pptx",
}


def _is_minified(path: str) -> bool:
    name = Path(path).name.lower()
    return ".min." in name or name.endswith((".min.js", ".min.css", ".map"))


def filter_repo_files(
    entries: Iterable[tuple[str, bytes]],
    *,
    max_file_bytes: int = 500_000,
    max_files: int = 400,
) -> tuple[list[RepoFile], int, list[str]]:
    """Turn (path, bytes) entries into indexable text files, with caps."""
    files: list[RepoFile] = []
    skipped = 0
    notes: list[str] = []
    # Prefer docs and source over everything else when capping.
    def priority(item: tuple[str, bytes]) -> tuple[int, str]:
        p = item[0].lower()
        name = Path(p).name
        if name.startswith("readme"):
            return (0, p)
        if p.endswith((".md", ".rst", ".txt")):
            return (1, p)
        if "/test" in p or p.startswith("test"):
            return (3, p)
        return (2, p)

    for path, data in sorted(entries, key=priority):
        parts = set(Path(path).parts)
        ext = Path(path).suffix.lower()
        if (
            parts & SKIP_DIRS
            or Path(path).name in SKIP_FILES
            or ext in BINARY_EXTENSIONS
            or _is_minified(path)
            or len(data) > max_file_bytes
            or b"\x00" in data[:4096]
        ):
            skipped += 1
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            skipped += 1
            continue
        if not text.strip():
            skipped += 1
            continue
        if len(files) >= max_files:
            skipped += 1
            continue
        files.append(RepoFile(path=path, text=text))
    if skipped:
        notes.append(
            f"Skipped {skipped} file(s): binaries, vendored/build dirs, "
            "lockfiles, minified or oversized files."
        )
    if len(files) >= max_files:
        notes.append(f"Indexed the first {max_files} files (cap reached).")
    return files, skipped, notes


def _default_fetcher(url: str, headers: dict) -> tuple[int, bytes]:
    import urllib.error
    import urllib.request

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read() if hasattr(exc, "read") else b""


def download_repo(
    ref: RepoRef,
    *,
    token: str = "",
    fetcher: Optional[Fetcher] = None,
    max_file_bytes: int = 500_000,
    max_files: int = 400,
) -> RepoDownload:
    """Download a repo zipball from codeload and extract indexable files.

    ``token`` (optional, for private repos) is used only in the
    Authorization header of this one request and is never stored or echoed.
    """
    fetch = fetcher or _default_fetcher
    branch = ref.ref or "HEAD"
    url = f"https://codeload.github.com/{ref.owner}/{ref.repo}/zip/{branch}"
    headers = {"User-Agent": "RepoMind/0.1", "Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        status, body = fetch(url, headers)
    except Exception as exc:
        raise GitHubError(f"Could not reach GitHub to download {ref.slug}: {exc}") from exc

    if status in (401, 403):
        raise GitHubError(
            "GitHub rejected the request (401/403): the token is invalid, "
            "expired, or doesn't have access to this repository. For a "
            "private repo, use a fine-grained token with read-only "
            "Contents permission for that repo."
        )
    if status == 404:
        if token:
            raise GitHubError(
                f"Repository {ref.slug} not found, or your token can't see it. "
                "Check the URL and that the token is scoped to this repo."
            )
        raise GitHubError(
            f"Repository {ref.slug} not found. If it's private, add a "
            "GitHub token with read-only Contents access and try again."
        )
    if status != 200:
        raise GitHubError(f"GitHub returned HTTP {status} for {ref.slug}.")

    try:
        archive = zipfile.ZipFile(io.BytesIO(body))
    except zipfile.BadZipFile as exc:
        raise GitHubError(f"GitHub sent an unreadable archive for {ref.slug}.") from exc

    entries: list[tuple[str, bytes]] = []
    for info in archive.infolist():
        if info.is_dir():
            continue
        # Zipball paths look like "repo-branch/path/to/file" — strip the root.
        parts = info.filename.split("/", 1)
        if len(parts) < 2 or not parts[1]:
            continue
        if info.file_size > max_file_bytes:
            entries.append((parts[1], b"\x00oversized"))  # counted as skipped
            continue
        entries.append((parts[1], archive.read(info)))

    files, skipped, notes = filter_repo_files(
        entries, max_file_bytes=max_file_bytes, max_files=max_files
    )
    if not files:
        raise GitHubError(
            f"No indexable text/code files found in {ref.slug} "
            "(everything was binary, vendored, or oversized)."
        )
    return RepoDownload(ref=ref, files=files, skipped=skipped, notes=notes)


def load_local_repo(path: str | Path, *, max_file_bytes: int = 500_000,
                    max_files: int = 400) -> RepoDownload:
    """Ingest a local directory (used by the CLI and tests; no network)."""
    root = Path(path)
    if not root.is_dir():
        raise GitHubError(f"Not a directory: {path}")
    entries = []
    for file in sorted(root.rglob("*")):
        if file.is_file():
            rel = str(file.relative_to(root))
            try:
                entries.append((rel, file.read_bytes()))
            except OSError:
                continue
    files, skipped, notes = filter_repo_files(
        entries, max_file_bytes=max_file_bytes, max_files=max_files
    )
    ref = RepoRef(owner="local", repo=root.name)
    return RepoDownload(ref=ref, files=files, skipped=skipped, notes=notes)
