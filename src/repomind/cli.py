"""Command-line demo: ingest a repo/document and chat in the terminal.

Examples:
    python -m repomind.cli --repo https://github.com/owner/repo
    python -m repomind.cli --repo owner/private-repo --token   # prompts securely
    python -m repomind.cli --file notes.pdf --file spec.docx
    python -m repomind.cli --local ./some-project
"""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

from .documents import DocumentError
from .github_ingest import GitHubError
from .service import RepoMind


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="repomind", description=__doc__)
    parser.add_argument("--repo", help="GitHub repo URL or owner/repo")
    parser.add_argument("--token", action="store_true",
                        help="prompt for a GitHub token (private repos); "
                             "or set GITHUB_TOKEN")
    parser.add_argument("--file", action="append", default=[],
                        help="document to ingest (repeatable)")
    parser.add_argument("--local", help="local directory to ingest")
    parser.add_argument("--ask", help="ask one question and exit")
    args = parser.parse_args(argv)

    mind = RepoMind()
    try:
        if args.repo:
            token = getpass.getpass("GitHub token (input hidden): ") if args.token else ""
            source = mind.ingest_github(args.repo, token=token)
            print(f"Indexed {source.name}: {source.file_count} files, "
                  f"{source.chunk_count} chunks.")
        if args.local:
            source = mind.ingest_local(args.local)
            print(f"Indexed {source.name}: {source.file_count} files, "
                  f"{source.chunk_count} chunks.")
        for filename in args.file:
            source = mind.ingest_document(Path(filename).name,
                                          Path(filename).read_bytes())
            print(f"Indexed {source.name}: {source.chunk_count} chunks.")
    except (GitHubError, DocumentError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.ask:
        print(mind.chat("cli", args.ask).answer)
        return 0

    print("\nAsk anything (follow-ups remember context). Ctrl-D / 'quit' to exit.")
    while True:
        try:
            message = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if message.lower() in {"quit", "exit"}:
            return 0
        if message:
            print("\n" + mind.chat("cli", message).answer)


if __name__ == "__main__":
    raise SystemExit(main())
